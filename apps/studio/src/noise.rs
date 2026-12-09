//! The noise chain. The hot-pixel mask is a sensor setting written through the driver's `pxl_set` control
//! (`sensor.rs`), so muted pixels never leave the chip and every clip notes the mask it was recorded with. The SDK's
//! background-activity filter (`unievent-filter-k`) runs on the view lane only: recordings, Save last and motion clips
//! keep every event the sensor sent, and the filter's exclusions are counted as filtered for display, apart from
//! losses. Learn noise counts every pixel for 10 s of a still scene with the sensor mask off and mutes the pixels
//! above 50 events/s.

use crate::engine::{lock, now_utc, utc, Fnv};
use crate::state::Shared;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use unievent_core::EventCD;
use unievent_filter_k::{Adaptive, Baf, Config, Counts, Filter, Neighbourhood, Roi, Window};

pub const W: usize = 320;
pub const H: usize = 320;
pub const N: usize = W * H;
/// One bit per pixel, row-major, bit `i % 32` of word `i / 32`; a set bit mutes the pixel (the filter's mask layout).
pub const WORDS: usize = N / 32;
pub const ROI: Roi = Roi { x: 0, y: 0, width: W as u16, height: H as u16 };
/// Adaptive window: `dt = 50 ms / (events per active pixel per second)` over the quietest of the last 10
/// one-second windows, clamped to 5 to 50 ms.
pub const ADAPTIVE: Adaptive = Adaptive { period: 1_000_000, history: 10, k: 50_000, dt_min: 5_000, dt_max: 50_000 };
/// Learn noise: 1 s to settle once the sensor mask is off, then 10 s of sensor time counted.
pub const LEARN_SKIP_US: i64 = 1_000_000;
pub const LEARN_US: i64 = 10_000_000;
/// A pixel firing above this many events per second in a still scene is muted.
pub const LEARN_RATE: f64 = 50.0;
/// History fed to the filter before a replay's first drawn event, so that event can find its neighbours.
pub const WARM_US: i64 = 50_000;
/// Legacy hot-pixel mask path migrated once on first launch when no Studio mask exists yet.
pub const OLD_MASK: &str = "genx/masks/hot_gt50.npy";
/// The IMX636's mask in force, sensor pixels (1280x720) as `x,y` lines in the masks folder: Learn noise writes it and
/// every camera start programs it, with the `--mask` file's pixels.
pub const IMX636_MASK_FILE: &str = "imx636_mask.csv";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// The picture: the muted pixels' mirror, then one of the 8 neighbours within the adaptive window.
    Clean,
    /// The picture: the mirror, then two neighbours.
    Max,
    /// Nothing hidden in the picture. The sensor mask is its own setting ([`Noise::mute`]), never this choice.
    All,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "clean" => Some(Mode::Clean),
            "max" => Some(Mode::Max),
            "all" => Some(Mode::All),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Mode::Clean => "clean",
            Mode::Max => "max",
            Mode::All => "all",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Mode::Clean => "Clean",
            Mode::Max => "Max clean",
            Mode::All => "Show everything",
        }
    }
    pub fn masked(self) -> bool {
        self != Mode::All
    }
    pub fn baf(self) -> Option<Baf> {
        let min_support = match self {
            Mode::Clean => 1,
            Mode::Max => 2,
            Mode::All => return None,
        };
        Some(Baf { neighbourhood: Neighbourhood::Block, min_support, window: Window::Adaptive(ADAPTIVE) })
    }
}

/// A hot-pixel mask: the muted pixels.
#[derive(Debug)]
pub struct Mask {
    /// (x, y), sorted by row and unique.
    pub xy: Vec<(u16, u16)>,
    pub words: Vec<u32>,
    /// Its file under `<data>/masks/`.
    pub file: String,
    pub hash: String,
    /// How it was made (the Learn noise numbers), when known.
    pub info: Value,
}

impl Mask {
    pub fn new(mut xy: Vec<(u16, u16)>, file: String, info: Value) -> Mask {
        xy.retain(|&(x, y)| (x as usize) < W && (y as usize) < H);
        xy.sort_unstable_by_key(|&(x, y)| (y, x));
        xy.dedup();
        let mut words = vec![0u32; WORDS];
        for &(x, y) in &xy {
            let i = y as usize * W + x as usize;
            words[i / 32] |= 1 << (i % 32);
        }
        let mut h = Fnv::default();
        h.add(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        Mask { xy, words, file, hash: h.hex(), info }
    }
    pub fn json(&self) -> Value {
        json!({ "file": self.file, "pixels": self.xy.len(), "hash": self.hash, "info": self.info })
    }

    /// `json` with every muted pixel as `[x, y]`: what a recording lists.
    pub fn json_with_pixels(&self) -> Value {
        let mut v = self.json();
        v["xy"] = json!(self.xy.iter().map(|&(x, y)| [x, y]).collect::<Vec<_>>());
        v
    }
}

/// The driver's grid rows (`genx_hw.py` `_grid_bytes`): bit `x % 32` of word `x / 32` set means pixel `x` is on.
/// Every pixel on, then the mask's pixels off.
pub fn rows(m: Option<&Mask>) -> Vec<[u32; 10]> {
    let mut r = vec![[u32::MAX; 10]; H];
    for &(x, y) in m.map_or(&[][..], |m| &m.xy[..]) {
        r[y as usize][x as usize / 32] &= !(1u32 << (x % 32));
    }
    r
}


// ---------------------------------------------------------------------------------------------------------- .npy

/// Pixels of an `.npy` array of shape (N, 2), x then y, any little-endian integer type: the old viewer's format, so
/// its `hot_gt50.npy` loads as is.
pub fn read_npy(b: &[u8]) -> Result<Vec<(u16, u16)>, String> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err("not a .npy file".into());
    }
    let (hl, off) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10usize),
        2 | 3 if b.len() >= 12 => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
        v => return Err(format!(".npy version {v} is not supported")),
    };
    let hdr = b.get(off..off.saturating_add(hl)).and_then(|h| std::str::from_utf8(h).ok()).ok_or(".npy header is damaged")?;
    let descr = hdr.split("'descr':").nth(1).and_then(|s| s.split('\'').nth(1)).ok_or(".npy header has no type")?;
    if hdr.contains("'fortran_order': True") {
        return Err(".npy in Fortran order is not supported".into());
    }
    let shape: Vec<usize> = hdr.split("'shape':").nth(1).and_then(|s| s.split('(').nth(1)).and_then(|s| s.split(')').next()).ok_or(".npy header has no shape")?
        .split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse::<usize>().map_err(|_| ".npy shape is damaged".to_string())).collect::<Result<_, _>>()?;
    let n = match shape[..] {
        [0] => 0,
        [n, 2] => n,
        _ => return Err(format!(".npy shape {shape:?} is not (N, 2)")),
    };
    if n > N {
        return Err(format!(".npy holds {n} pixels, more than the sensor's {N}"));
    }
    let size = match descr {
        "<i2" | "<u2" => 2,
        "<i4" | "<u4" => 4,
        "<i8" | "<u8" => 8,
        d => return Err(format!(".npy type {d} is not a little-endian integer")),
    };
    let data = b.get(off.saturating_add(hl)..).ok_or(".npy header is damaged")?;
    if data.len() < n * 2 * size {
        return Err(".npy file is shorter than its shape".into());
    }
    let signed = descr.starts_with("<i");
    let val = |k: usize| -> i64 {
        let s = &data[k * size..(k + 1) * size];
        match (size, signed) {
            (2, true) => i16::from_le_bytes([s[0], s[1]]) as i64,
            (2, false) => u16::from_le_bytes([s[0], s[1]]) as i64,
            (4, true) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64,
            (4, false) => u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64,
            (_, true) => i64::from_le_bytes(s.try_into().unwrap_or([0; 8])),
            (_, false) => u64::from_le_bytes(s.try_into().unwrap_or([0; 8])).min(i64::MAX as u64) as i64,
        }
    };
    let mut xy = Vec::with_capacity(n);
    for k in 0..n {
        let (x, y) = (val(2 * k), val(2 * k + 1));
        if !(0..W as i64).contains(&x) || !(0..H as i64).contains(&y) {
            return Err(format!(".npy pixel ({x}, {y}) is outside the 320 x 320 sensor"));
        }
        xy.push((x as u16, y as u16));
    }
    Ok(xy)
}

/// An `.npy` int32 array of shape (N, 2), the format `read_npy` and the old viewer read.
pub fn write_npy(xy: &[(u16, u16)]) -> Vec<u8> {
    let mut hdr = format!("{{'descr': '<i4', 'fortran_order': False, 'shape': ({}, 2), }}", xy.len());
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(' ');
    }
    hdr.push('\n');
    let mut b = Vec::with_capacity(10 + hdr.len() + xy.len() * 8);
    b.extend_from_slice(b"\x93NUMPY\x01\x00");
    b.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    b.extend_from_slice(hdr.as_bytes());
    for &(x, y) in xy {
        b.extend_from_slice(&(x as i32).to_le_bytes());
        b.extend_from_slice(&(y as i32).to_le_bytes());
    }
    b
}

/// A mask file name: a plain `.npy` name inside the masks folder, never a path.
pub fn mask_name_ok(f: &str) -> bool {
    f.len() > 4 && f.ends_with(".npy") && !f.starts_with('.') && f.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
}

/// The largest mask file read: every sensor pixel as two int64 values, plus a header.
pub const MASK_MAX_BYTES: u64 = (N as u64) * 16 + 4096;
/// The largest mask sidecar read.
const SIDECAR_MAX_BYTES: u64 = 64 << 10;

/// A file's bytes, refused before reading when it is larger than `cap`.
fn read_capped(path: &Path, cap: u64) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    if len > cap {
        return Err(format!("{len} bytes, more than a mask file can be ({cap})"));
    }
    let mut b = Vec::with_capacity(len as usize);
    f.take(cap + 1).read_to_end(&mut b).map_err(|e| e.to_string())?;
    if b.len() as u64 > cap {
        return Err("the file grew while it was read".into());
    }
    Ok(b)
}

pub fn load_mask(dir: &Path, file: &str) -> Result<Mask, String> {
    if !mask_name_ok(file) {
        return Err(format!("{file} is not a mask file name"));
    }
    let b = read_capped(&dir.join(file), MASK_MAX_BYTES).map_err(|e| format!("{file}: {e}"))?;
    let xy = read_npy(&b).map_err(|e| format!("{file}: {e}"))?;
    let info = read_capped(&dir.join(file.replace(".npy", ".json")), SIDECAR_MAX_BYTES).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    Ok(Mask::new(xy, file.to_string(), info))
}

/// Writes the mask and its sidecar (temporary names, then renamed into place).
pub fn save_mask(dir: &Path, file: &str, xy: &[(u16, u16)], info: &Value) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let put = |name: String, bytes: Vec<u8>| -> Result<(), String> {
        let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, bytes).map_err(|e| format!("{name}: {e}"))?;
        std::fs::rename(&tmp, dir.join(&name)).map_err(|e| format!("{name}: {e}"))
    };
    put(file.replace(".npy", ".json"), serde_json::to_vec_pretty(info).unwrap_or_default())?;
    put(file.to_string(), write_npy(xy))
}

// ------------------------------------------------------------------------------------------------ anti-flicker

/// The sensor's anti-flicker filter (`genx_hw.py` `afk_enable`, OpenEB 5.1.1 `AntiFlickerFilter::enable`, GenX320
/// branch). Off by default, as in the parameter table (`unievent-profile` `sensor.afk*`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Afk {
    pub on: bool,
    pub low_hz: u32,
    pub high_hz: u32,
    pub duty_pct: f64,
    pub start: u8,
    pub stop: u8,
    pub band_stop: bool,
}

impl Default for Afk {
    fn default() -> Self {
        Afk { on: false, low_hz: 50, high_hz: 520, duty_pct: 50.0, start: 6, stop: 4, band_stop: true }
    }
}

impl Afk {
    /// These settings with the fields of `v` changed, checked against the parameter table's ranges.
    pub fn merged(&self, v: &Value) -> Result<Afk, String> {
        let mut a = *self;
        let int = |k: &str, lo: i64, hi: i64| -> Result<Option<i64>, String> {
            match v.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(x) => match x.as_f64() {
                    Some(f) if f.is_finite() && (lo as f64..=hi as f64).contains(&f.round()) => Ok(Some(f.round() as i64)),
                    _ => Err(format!("{k} must be between {lo} and {hi}")),
                },
            }
        };
        if let Some(b) = v.get("on") {
            a.on = b.as_bool().ok_or("on must be true or false")?;
        }
        if let Some(b) = v.get("band_stop") {
            a.band_stop = b.as_bool().ok_or("band_stop must be true or false")?;
        }
        if let Some(x) = int("low_hz", 50, 520)? {
            a.low_hz = x as u32;
        }
        if let Some(x) = int("high_hz", 50, 520)? {
            a.high_hz = x as u32;
        }
        if let Some(x) = int("duty_pct", 1, 100)? {
            a.duty_pct = x as f64;
        }
        if let Some(x) = int("start", 0, 7)? {
            a.start = x as u8;
        }
        if let Some(x) = int("stop", 0, 7)? {
            a.stop = x as u8;
        }
        if a.low_hz > a.high_hz {
            return Err(format!("The low edge ({} Hz) is above the high edge ({} Hz).", a.low_hz, a.high_hz));
        }
        Ok(a)
    }

    /// The register values `afk_enable` writes: `afk/invalidation` (0xC0C0), `afk/filter_period` (0xC00C) and the low
    /// 7 bits of `afk/afk_param` (0xC008).
    pub fn regs(&self) -> (u32, u32, u32) {
        let min_p = ((1e6 / self.high_hz.max(1) as f64) as u32) >> 7;
        let max_p = ((1e6 / self.low_hz.max(1) as f64) as u32) >> 7;
        let clk_period_ns = 1000.0 / 25.0;
        let inv = ((2u32 << 15) as f64 - (128 * (3 + max_p)) as f64) * 5.0 * 1000.0 / (160.0 * 5.0 * clk_period_ns);
        let timeout = (inv as i64 - 4).clamp(0, 4095) as u32;
        let inval = 4 | timeout << 12 | 5 << 24;
        // Python's round() rounds halves to even
        let idc = (16.0 * (100.0 - self.duty_pct) / 100.0).round_ties_even().clamp(0.0, 15.0) as u32;
        let period = min_p | max_p << 8 | idc << 16;
        let param = (self.stop as u32 & 7) | (self.start as u32 & 7) << 3 | (!self.band_stop as u32) << 6;
        (inval, period, param)
    }
}

// ------------------------------------------------------------------------------------------------- shared state

/// Learn noise while it runs.
#[derive(Clone, Debug)]
pub struct Learn {
    pub id: u64,
    /// clearing (the sensor mask goes off), counting, computing.
    pub phase: &'static str,
    /// Set when the sensor confirmed the mask off: the camera start and the newest packet sequence then. Counting
    /// takes only packets after it, from the same camera start.
    pub boundary: Option<(u64, u64)>,
    /// The sensor time counted, `(from, to]`, set by the live thread when counting starts.
    pub span: Option<(i64, i64)>,
    pub progress: f64,
}

/// What the sensor is known to hold: the mask a confirmed write left in one camera start, for one revision of the
/// settings.
#[derive(Clone, Debug)]
pub struct Held {
    pub rev: u64,
    pub cam: u64,
    pub mask: Option<Arc<Mask>>,
    pub utc: String,
}

/// The noise settings and state every thread reads.
pub struct Noise {
    /// The picture's noise choice. It never changes what the sensor sends or what recordings hold.
    pub mode: Mode,
    pub mask: Option<Arc<Mask>>,
    /// "Mute stuck pixels": the mask is on the sensor (recordings skip those pixels and list them). Off: every pixel
    /// sends. Only this switch, Learn noise, Undo and Forget change the sensor mask.
    pub mute: bool,
    /// The mask before the last change (`Some(None)`: there was none), for Undo.
    pub undo: Option<Option<Arc<Mask>>>,
    pub afk: Afk,
    pub learn: Option<Learn>,
    /// The last Learn noise, Undo or Forget, in words and numbers.
    pub result: Option<Value>,
    /// The last mask write: state (writing, applied, cleared, failed), its revision and camera start, pixels,
    /// when, seconds, message. [`Noise::mask_state`] says what holds now.
    pub sensor: Value,
    /// Sensor mask writes so far.
    pub writes: u64,
    pub afk_state: Value,
    /// Revision of what the sensor should hold (mask, mode, Learn noise): every change counts one.
    pub rev: u64,
    /// The camera start the sensor state belongs to, and whether the camera streams.
    pub cam: u64,
    pub streaming: bool,
    /// Set only by a confirmed write in the running camera start; cleared when a write starts or the camera stops.
    pub held: Option<Held>,
    live: bool,
    /// The live view filter's numbers, from the live thread.
    pub view: Value,
    pub dir: PathBuf,
    next_id: u64,
    /// The IMX636 pixels of `--mask FILE.csv`, programmed at every camera start.
    pub imx636_file: Vec<(u16, u16)>,
    /// The IMX636 mask the running camera start programmed (sensor pixels).
    pub imx636_held: Vec<(u16, u16)>,
    /// Learn noise saved a new IMX636 mask: the live thread starts the camera again to program it.
    pub imx636_restart: bool,
    /// The IMX636 settings the camera holds (studio imx636.rs), named in every clip's sensor history.
    pub imx636_settings: Value,
}

impl Noise {
    /// The settings in `studio.json` (`p`), or, when Studio has never had any and runs the camera, the old viewer's
    /// mask (`OLD_MASK` under the home folder) if this computer has it. The second value says the settings changed.
    pub fn load(data_dir: &Path, p: Option<&Value>, live: bool) -> (Noise, bool) {
        let dir = data_dir.join("masks");
        let p = p.cloned().unwrap_or(Value::Null);
        let mut warn = None;
        let mut get = |k: &str| -> Option<Option<Arc<Mask>>> {
            match p.get(k)? {
                Value::String(f) => match load_mask(&dir, f) {
                    Ok(m) => Some(Some(Arc::new(m))),
                    Err(e) => {
                        warn = Some(format!("The saved mask could not be read ({e}), so no pixels are muted."));
                        Some(None)
                    }
                },
                _ => Some(None),
            }
        };
        let mut mask = get("mask").flatten();
        let undo = get("undo");
        let mut changed = false;
        if p.is_null() && live {
            if let Some(m) = import_old(&dir) {
                mask = Some(Arc::new(m));
                changed = true;
            }
        }
        let n = Noise {
            mode: p.get("mode").and_then(Value::as_str).and_then(Mode::parse).unwrap_or(Mode::Clean),
            mask,
            mute: p.get("mute").and_then(Value::as_bool).unwrap_or(true),
            undo,
            afk: p.get("afk").and_then(|v| Afk::default().merged(v).ok()).unwrap_or_default(),
            learn: None,
            result: warn.map(|w| json!({ "ok": false, "message": w })).or_else(|| p.get("result").cloned()),
            sensor: json!({ "state": if live { "waiting" } else { "none" } }),
            writes: 0,
            afk_state: json!({ "state": if live { "waiting" } else { "none" } }),
            rev: 1,
            cam: 0,
            streaming: false,
            held: None,
            live,
            view: Value::Null,
            dir,
            next_id: 1,
            imx636_file: Vec::new(),
            imx636_held: Vec::new(),
            imx636_restart: false,
            imx636_settings: Value::Null,
        };
        (n, changed || p.is_null())
    }

    pub fn persist(&self) -> Value {
        let mut m = Map::new();
        m.insert("mode".into(), json!(self.mode.name()));
        m.insert("mask".into(), json!(self.mask.as_ref().map(|k| k.file.clone())));
        m.insert("mute".into(), json!(self.mute));
        if let Some(u) = &self.undo {
            m.insert("undo".into(), json!(u.as_ref().map(|k| k.file.clone())));
        }
        m.insert("afk".into(), json!(self.afk));
        if let Some(r) = &self.result {
            m.insert("result".into(), r.clone());
        }
        Value::Object(m)
    }

    /// The mask the sensor should hold now: the saved mask while "Mute stuck pixels" is on, none while it is off or
    /// Learn noise counts. The picture's noise choice plays no part.
    pub fn sensor_wants(&self) -> Option<Arc<Mask>> {
        if self.learn.is_some() || !self.mute {
            None
        } else {
            self.mask.clone()
        }
    }

    /// The software mirror of the saved mask in the picture (files, replays, Learn noise and "Mute stuck pixels" off
    /// send those pixels): Clean and Max clean hide them; Show everything draws every event. A picture choice only.
    pub fn view_mask(&self) -> Option<Arc<Mask>> {
        if self.mode.masked() {
            self.mask.clone()
        } else {
            None
        }
    }

    pub fn new_learn(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.learn = Some(Learn { id, phase: "clearing", boundary: None, span: None, progress: 0.0 });
        self.rev += 1;
        id
    }

    /// What the sensor should hold changed: one more revision, so no earlier write counts as applying it.
    pub fn want_changed(&mut self) {
        self.rev += 1;
    }

    /// A camera start (`streaming`) or stop: nothing written before it is known to hold any more.
    pub fn camera(&mut self, cam: u64, streaming: bool) {
        self.cam = cam;
        self.streaming = streaming;
        self.held = None;
        if streaming {
            // the start sequence writes anti-flicker last; until it reads back, the state of the last one is not known
            self.afk_state = json!({ "state": "writing", "message": "Anti-flicker is written at the camera start." });
        } else {
            self.sensor = json!({ "state": "waiting", "message": "The camera stopped. The mask is written again when it starts." });
            self.afk_state = json!({ "state": "waiting", "message": "The camera stopped. Anti-flicker is written again when it starts." });
        }
    }

    /// The mask on the sensor now: none (a file), waiting (no camera), applied or cleared (a confirmed write of the
    /// current settings in this camera start), not_responding (the supervisor gave up on this camera start),
    /// failed (the last write of the settings failed), else writing.
    pub fn mask_state(&self) -> &'static str {
        if !self.live {
            return "none";
        }
        if !self.streaming {
            return "waiting";
        }
        // The supervisor report covers the camera start, including a Learn noise revision cancelled by it.
        if self.sensor["state"] == "not_responding" && self.sensor["cam"].as_u64() == Some(self.cam) {
            return "not_responding";
        }
        if let Some(h) = self.held.as_ref().filter(|h| h.rev == self.rev && h.cam == self.cam) {
            return if h.mask.is_some() { "applied" } else { "cleared" };
        }
        let last = |k: &str| self.sensor.get(k).and_then(Value::as_u64);
        if self.sensor["state"] == "failed" && last("rev") == Some(self.rev) && last("cam") == Some(self.cam) {
            return "failed";
        }
        "writing"
    }

    pub fn json(&self) -> Value {
        let learn = self.learn.as_ref().map(|l| {
            let left = l.span.map_or((LEARN_SKIP_US + LEARN_US) as f64 / 1e6, |_| (1.0 - l.progress) * LEARN_US as f64 / 1e6);
            json!({ "phase": l.phase, "progress": l.progress, "left_s": left, "seconds": LEARN_US / 1_000_000 })
        });
        let modes: Vec<Value> = [Mode::Clean, Mode::Max, Mode::All].iter().map(|m| json!({ "id": m.name(), "label": m.label() })).collect();
        json!({
            "mode": self.mode.name(), "label": self.mode.label(), "modes": modes, "mute": self.mute,
            "mask": self.mask.as_ref().map(|m| m.json()), "undo": self.undo.is_some(), "learn": learn, "result": self.result,
            "sensor": self.sensor_json(), "afk": self.afk, "afk_state": self.afk_state, "view": self.view,
            "learn_rate_ev_s": LEARN_RATE, "learn_s": LEARN_US / 1_000_000,
        })
    }

    /// The last write report with the state that holds now, and the mask the sensor is known to hold.
    pub fn sensor_json(&self) -> Value {
        let mut v = self.sensor.clone();
        if !v.is_object() {
            v = json!({});
        }
        v["state"] = json!(self.mask_state());
        v["held"] = json!(self.held.as_ref().map(|h| json!({ "mask": h.mask.as_ref().map(|m| m.json()), "rev": h.rev, "utc": h.utc })));
        v
    }

    /// The sensor settings as the sensor holds them, for a clip: the mask only when a confirmed write put it there
    /// (`mask_state` says so), anti-flicker as read back, and the picture's noise choice.
    /// The mask the sensor confirmed holding in this camera start.
    pub fn held_mask(&self) -> Option<Arc<Mask>> {
        self.held.as_ref().filter(|h| h.cam == self.cam && self.streaming).and_then(|h| h.mask.clone())
    }

    pub fn clip_meta(&self) -> Value {
        let state = self.mask_state();
        let held = self.held.as_ref().filter(|h| h.cam == self.cam && self.streaming);
        json!({ "mask": held.and_then(|h| h.mask.as_ref()).map(|m| m.json()), "mask_state": state, "mask_confirmed": held.is_some() && matches!(state, "applied" | "cleared"),
                "mute": self.mute, "afk": self.afk_state.get("params"), "afk_state": self.afk_state.get("state"), "afk_pipe": self.afk_state.get("pipe"),
                "learning": self.learn.is_some(), "view_noise": self.mode.name(), "imx636": self.imx636_settings })
    }
}

/// The old viewer's mask, copied into the masks folder, when this computer has one.
fn import_old(dir: &Path) -> Option<Mask> {
    let home = std::env::var_os("HOME")?;
    let src = Path::new(&home).join(OLD_MASK);
    let b = read_capped(&src, MASK_MAX_BYTES).ok()?;
    let xy = read_npy(&b).ok()?;
    let info = json!({ "source": src.display().to_string(), "imported_utc": now_utc(), "note": "the old viewer's mask (pixels above 50 events/s in a still scene)" });
    save_mask(dir, "hot_gt50.npy", &xy, &info).ok()?;
    Some(Mask::new(xy, "hot_gt50.npy".into(), info))
}

/// Pixels above `LEARN_RATE` over `secs` seconds of counts, and the event rate before and after muting them.
pub fn decide(counts: &[u32], secs: f64) -> (Vec<(u16, u16)>, f64, f64) {
    decide_in(counts, W, secs)
}

/// [`decide`] over a sensor `w` pixels wide.
pub fn decide_in(counts: &[u32], w: usize, secs: f64) -> (Vec<(u16, u16)>, f64, f64) {
    let secs = secs.max(1e-3);
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let mut muted = 0u64;
    let mut xy = Vec::new();
    for (i, &c) in counts.iter().enumerate() {
        if c as f64 / secs > LEARN_RATE {
            xy.push(((i % w) as u16, (i / w) as u16));
            muted += c as u64;
        }
    }
    (xy, total as f64 / secs, (total - muted) as f64 / secs)
}

/// A count with thousands separators, as the page shows numbers.
pub fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (k, c) in s.chars().enumerate() {
        if k > 0 && (s.len() - k) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Counts every pixel over `(from, to]` of sensor time on the live thread. It is armed at the confirmed unmask
/// (camera start `cam`, packets after `after_seq`); the first RAW packet after it that carries sensor time starts the
/// span (its time plus `LEARN_SKIP_US` is `from`) in that packet's clock epoch.
pub struct Learner {
    pub id: u64,
    pub cam: u64,
    pub after_seq: u64,
    pub from: i64,
    pub to: i64,
    pub counts: Vec<u32>,
    pub events: u64,
    /// The live thread's clock epoch the span is in (a new time base makes a new epoch).
    pub epoch: u64,
    /// Frames of the span the capture decoded from a cleared or doubted time base (the GenX320 backend's
    /// TIME_BASE_BREAKS): routine on the live sensor, several a second, so they are counted and recorded, not fatal.
    pub resyncs: u64,
    /// The counted sensor's size: 320 x 320, or the IMX636's 1280 x 720.
    pub w: usize,
    pub h: usize,
}

impl Learner {
    #[cfg(test)]
    pub fn new(id: u64, from: i64) -> Learner {
        Learner { id, cam: 0, after_seq: 0, from, to: from + LEARN_US, counts: vec![0; N], events: 0, epoch: 0, resyncs: 0, w: W, h: H }
    }

    /// A learner waiting for the first packet after the boundary.
    pub fn armed(id: u64, cam: u64, after_seq: u64) -> Learner {
        Learner { id, cam, after_seq, from: i64::MAX, to: i64::MAX, counts: vec![0; N], events: 0, epoch: 0, resyncs: 0, w: W, h: H }
    }

    /// This learner counting a `w` x `h` sensor.
    pub fn sized(mut self, w: usize, h: usize) -> Learner {
        self.counts = vec![0; w * h];
        (self.w, self.h) = (w, h);
        self
    }

    /// Packet `seq` arrives (a RAW packet when `raw`, sensor time `t` when it carries any, clock epoch `epoch`): the
    /// span starts at the first RAW packet with sensor time after the boundary. Control packets, packets without time
    /// and packets at or before the boundary never start it. Returns whether it started now.
    pub fn begin(&mut self, seq: u64, raw: bool, t: Option<i64>, epoch: u64) -> bool {
        if self.started() || seq <= self.after_seq || !raw {
            return false;
        }
        match t {
            Some(t) => {
                self.start(t);
                self.epoch = epoch;
                true
            }
            None => false,
        }
    }

    /// A packet's evidence for a started span: frames missing from the receiver's sequence (`lost`) or a new clock
    /// epoch end it (the reason is returned); `resynced` frames decoded from a cleared time base are counted for the
    /// result, since the GenX320 stream has several a second and each costs at most the events before its frame's
    /// first time word.
    pub fn evidence(&mut self, epoch: u64, lost: bool, resynced: u64) -> Option<&'static str> {
        if !self.started() {
            return None;
        }
        if lost {
            return Some("the camera lost frames while it counted");
        }
        self.resyncs += resynced;
        (epoch != self.epoch).then_some("the sensor clock restarted")
    }

    /// Whether counting has a time span yet.
    pub fn started(&self) -> bool {
        self.from != i64::MAX
    }

    /// Starts the span at the first packet after the boundary, with sensor time `t`.
    pub fn start(&mut self, t: i64) {
        self.from = t + LEARN_SKIP_US;
        self.to = self.from + LEARN_US;
    }
    #[inline(always)]
    pub fn add(&mut self, x: u16, y: u16, t: i64) {
        if t > self.from && t <= self.to && (x as usize) < self.w && (y as usize) < self.h {
            let i = y as usize * self.w + x as usize;
            self.counts[i] = self.counts[i].saturating_add(1);
            self.events += 1;
        }
    }
    pub fn progress(&self, newest: i64) -> f64 {
        if !self.started() {
            return 0.0;
        }
        ((newest - self.from) as f64 / (self.to - self.from) as f64).clamp(0.0, 1.0)
    }
}

/// Ends Learn noise `l`: the pixels it found are added to the mask in force (the old mask stays for Undo), the
/// result is saved and goes to the sensor. The counts covered every packet of the span (the live thread cancels a
/// Learn noise whose packets were dropped), which the sidecar records.
pub fn finish(sh: &Arc<Shared>, l: Learner) {
    let dir = lock(&sh.noise).dir.clone();
    finish_with(sh, l, crate::clips::Clips::check_floor(crate::clips::disk(&dir)));
}

/// [`finish`] with the disk's admission (`disk`, the recordings' floor) given: a Learn noise that was
/// cancelled or replaced writes nothing, a full disk refuses before any file is written, and a cancel that comes while
/// the files are written removes them. Older learned masks are deleted afterwards ([`prune_masks`]).
fn finish_with(sh: &Arc<Shared>, l: Learner, disk: Result<(), String>) {
    let secs = (l.to - l.from) as f64 / 1e6;
    let (found, before, _) = decide(&l.counts, secs);
    let (old, dir) = {
        let n = lock(&sh.noise);
        if n.learn.as_ref().map(|x| x.id) != Some(l.id) {
            return;
        }
        (n.mask.clone(), n.dir.clone())
    };
    let mut xy: Vec<(u16, u16)> = old.as_ref().map_or_else(Vec::new, |m| m.xy.clone());
    let had = xy.len();
    xy.extend_from_slice(&found);
    let union = Mask::new(xy, String::new(), Value::Null);
    let xy = union.xy;
    let added = xy.len() - had;
    let muted: u64 = xy.iter().map(|&(x, y)| l.counts[y as usize * W + x as usize] as u64).sum();
    let after = (l.events.saturating_sub(muted)) as f64 / secs.max(1e-3);
    let (_, stamp) = utc(std::time::SystemTime::now());
    let file = format!("mask_{stamp}.npy");
    let info = json!({ "learned_utc": now_utc(), "seconds": secs, "rate_threshold_ev_s": LEARN_RATE, "pixels": xy.len(), "found": found.len(),
                       "added": added, "kept_from": old.as_ref().map(|m| m.file.clone()), "events": l.events, "before_ev_s": before.round(),
                       "after_ev_s": after.round(), "complete": l.resyncs == 0, "resynced_frames": l.resyncs, "camera_start": l.cam, "after_packet_seq": l.after_seq });
    let saved = disk.and_then(|()| save_mask(&dir, &file, &xy, &info));
    let msg;
    {
        let mut n = lock(&sh.noise);
        if n.learn.as_ref().map(|x| x.id) != Some(l.id) {
            // cancelled while the files were written: they were never in force
            if saved.is_ok() {
                remove_mask(&dir, &file);
            }
            return;
        }
        n.learn = None;
        n.want_changed();
        match saved {
            Err(e) => {
                msg = format!("Learn noise could not save the mask: {e}");
                n.result = Some(json!({ "ok": false, "message": msg }));
            }
            Ok(()) => {
                let px = xy.len();
                let m = Arc::new(Mask::new(xy, file, info));
                let old = n.mask.replace(m);
                n.undo = Some(old);
                // what Learn noise found is muted at the sensor; the picture's noise choice stays as it is
                n.mute = true;
                let still = if px > N / 20 { " That is more than 5% of the sensor: was the scene still?" } else { "" };
                let new = if had > 0 { format!(" ({} new)", group(added as u64)) } else { String::new() };
                msg = format!("{} noisy pixels muted{new}, noise {} to {} events/s.{still}", group(px as u64), group(before.round() as u64), group(after.round() as u64));
                n.result = Some(json!({ "ok": true, "kind": "learn", "pixels": px, "added": added, "before_ev_s": before.round(), "after_ev_s": after.round(), "message": msg, "utc": now_utc() }));
            }
        }
    }
    sh.noise_changed();
    save(sh);
    sh.event("info", "noise_learned", &msg, json!({}));
    crate::sensor::request(sh);
    prune_masks(sh);
}

/// Learned masks kept besides the one in force, the Undo mask and the old viewer's mask.
pub const MASKS_KEPT: usize = 8;

fn remove_mask(dir: &Path, file: &str) {
    let _ = std::fs::remove_file(dir.join(file));
    let _ = std::fs::remove_file(dir.join(file.replace(".npy", ".json")));
}

/// Deletes the learned masks (and their sidecars) past the newest [`MASKS_KEPT`]; never the mask in force, the Undo
/// mask or the old viewer's. Learned names carry their UTC stamp, so the newest sort last.
pub fn prune_masks(sh: &Shared) {
    let (dir, keep) = {
        let n = lock(&sh.noise);
        let mut keep = vec![OLD_MASK.rsplit('/').next().unwrap_or_default().to_string()];
        keep.extend(n.mask.as_ref().map(|m| m.file.clone()));
        if let Some(Some(u)) = &n.undo {
            keep.push(u.file.clone());
        }
        (n.dir.clone(), keep)
    };
    let Ok(rd) = std::fs::read_dir(&dir) else { return };
    let mut learned: Vec<String> = rd.filter_map(|e| e.ok()?.file_name().into_string().ok()).filter(|f| f.starts_with("mask_") && mask_name_ok(f)).collect();
    learned.sort_unstable_by(|a, b| b.cmp(a));
    for f in learned.into_iter().filter(|f| !keep.contains(f)).skip(MASKS_KEPT) {
        remove_mask(&dir, &f);
    }
}

/// The IMX636 mask Learn noise kept in the masks folder; none before the first Learn noise.
pub fn imx636_learned(dir: &Path) -> Result<Vec<(u16, u16)>, String> {
    match read_capped(&dir.join(IMX636_MASK_FILE), SIDECAR_MAX_BYTES) {
        Ok(b) => unievent_backend_imx636::capture::read_mask(&String::from_utf8_lossy(&b)).map_err(|e| format!("{IMX636_MASK_FILE}: {e}")),
        Err(_) if !dir.join(IMX636_MASK_FILE).exists() => Ok(Vec::new()),
        Err(e) => Err(format!("{IMX636_MASK_FILE}: {e}")),
    }
}

/// The IMX636 mask a camera start programs: the `--mask` file's pixels, then the learned ones.
pub fn imx636_start_mask(n: &Noise) -> Result<Vec<(u16, u16)>, String> {
    let mut xy = n.imx636_file.clone();
    for p in imx636_learned(&n.dir)? {
        if !xy.contains(&p) {
            xy.push(p);
        }
    }
    Ok(xy)
}

/// [`finish`] for the IMX636, whose mask is programmed at the camera start only: Learn noise counted the sensor's
/// pixels with the start's mask on, so what it finds is added to that mask (hottest first, up to the sensor's 64
/// slots), kept in [`IMX636_MASK_FILE`], and the camera starts again to program it.
pub fn finish_imx636(sh: &Arc<Shared>, l: Learner) {
    use unievent_backend_imx636::protocol::MASK_SLOTS;
    let secs = (l.to - l.from) as f64 / 1e6;
    let (mut found, before, _) = decide_in(&l.counts, l.w, secs);
    let (old, dir) = {
        let n = lock(&sh.noise);
        if n.learn.as_ref().map(|x| x.id) != Some(l.id) {
            return;
        }
        (n.imx636_held.clone(), n.dir.clone())
    };
    let count = |&(x, y): &(u16, u16)| l.counts[y as usize * l.w + x as usize] as u64;
    found.retain(|p| !old.contains(p));
    found.sort_by_key(|p| std::cmp::Reverse(count(p)));
    let left = found.len().saturating_sub(MASK_SLOTS.saturating_sub(old.len()));
    found.truncate(found.len() - left);
    let added = found.len();
    let xy: Vec<(u16, u16)> = old.iter().chain(&found).copied().collect();
    let muted: u64 = xy.iter().map(count).sum();
    let after = l.events.saturating_sub(muted) as f64 / secs.max(1e-3);
    let mut text = format!("# x,y: IMX636 mask from Studio Learn noise {}, {secs} s of sensor time, pixels above {LEARN_RATE} events/s, {} before\n", now_utc(), before.round());
    for &(x, y) in &xy {
        text.push_str(&format!("{x},{y}\n"));
    }
    let saved = crate::clips::Clips::check_floor(crate::clips::disk(&dir)).and_then(|()| {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let tmp = dir.join(format!(".{IMX636_MASK_FILE}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, text).map_err(|e| format!("{IMX636_MASK_FILE}: {e}"))?;
        std::fs::rename(&tmp, dir.join(IMX636_MASK_FILE)).map_err(|e| format!("{IMX636_MASK_FILE}: {e}"))
    });
    let msg;
    {
        let mut n = lock(&sh.noise);
        if n.learn.as_ref().map(|x| x.id) != Some(l.id) {
            return;
        }
        n.learn = None;
        n.want_changed();
        match saved {
            Err(e) => {
                msg = format!("Learn noise could not save the mask: {e}");
                n.result = Some(json!({ "ok": false, "message": msg }));
            }
            Ok(()) => {
                let px = xy.len();
                let new = if !old.is_empty() { format!(" ({} new)", group(added as u64)) } else { String::new() };
                let full = if left > 0 { format!(" The sensor holds {MASK_SLOTS}: {} quieter pixels stay on.", group(left as u64)) } else { String::new() };
                msg = format!("{} noisy pixels muted{new}, noise {} to {} events/s.{full}", group(px as u64), group(before.round() as u64), group(after.round() as u64));
                n.result = Some(json!({ "ok": true, "kind": "learn", "pixels": px, "added": added, "before_ev_s": before.round(), "after_ev_s": after.round(), "message": msg, "utc": now_utc() }));
                n.imx636_restart = added > 0;
            }
        }
    }
    sh.noise_changed();
    save(sh);
    sh.event("info", "noise_learned", &msg, json!({}));
}

/// Writes the noise settings to `studio.json`.
pub fn save(sh: &Shared) {
    let p = lock(&sh.noise).persist();
    sh.save(|ps| ps.noise = Some(p));
}

// ------------------------------------------------------------------------------------------------- view filter

/// The buffers a view filter borrows: the SDK filter's state over the 320 x 320 ROI, and the mask words.
pub struct Bufs {
    pub state: Vec<u32>,
    pub mask: Vec<u32>,
}

impl Default for Bufs {
    fn default() -> Self {
        Bufs { state: vec![0; Filter::<u32>::state_len(ROI).unwrap_or(0)], mask: vec![0; WORDS] }
    }
}

impl Bufs {
    pub fn set_mask(&mut self, m: Option<&Mask>) {
        match m {
            Some(m) => self.mask.copy_from_slice(&m.words),
            None => self.mask.fill(0),
        }
    }
}

fn config(mode: Mode, mask: &[u32]) -> Config<'_> {
    config_w(mode, mask, None)
}

/// `config` with the window fixed at `fixed` microseconds instead of adaptive (playback, see [`playback_dt`]).
fn config_w(mode: Mode, mask: &[u32], fixed: Option<u32>) -> Config<'_> {
    let baf = mode.baf().map(|b| match fixed {
        Some(dt) => Baf { window: Window::Fixed { dt }, ..b },
        None => b,
    });
    Config { roi: ROI, mask: mode.masked().then_some(mask), baf }
}

/// The adaptive rule (`ADAPTIVE`) applied to a recorded source's rate tape (`bins` events per `bin_us` from `t0`):
/// of the up to 10 complete one-second windows before `t` that the tape covers, the quietest gives
/// `k * active / events`, held to 5 to 50 ms; no such window, or an empty one, gives 50 ms. A function of `t` alone,
/// so a playhead reached by playing, seeking or reopening gets the same window.
pub fn playback_dt(t0: i64, bins: &[u32], bin_us: i64, t: i64, active: u64) -> u32 {
    let (p, a) = (ADAPTIVE.period as i64, ADAPTIVE);
    let cur = t.div_euclid(p);
    let mut quiet: Option<u64> = None;
    for w in cur - a.history as i64..cur {
        let (lo, hi) = (w * p, (w + 1) * p);
        if lo < t0 || bin_us <= 0 {
            continue;
        }
        let (b0, b1) = (((lo - t0) / bin_us) as usize, ((hi - t0) / bin_us) as usize);
        if b1 > bins.len() || b0 >= b1 {
            continue;
        }
        let ev: u64 = bins[b0..b1].iter().map(|&n| n as u64).sum();
        quiet = Some(quiet.map_or(ev, |q| q.min(ev)));
    }
    match quiet {
        Some(e) if e > 0 => (a.k as u64 * active / e).clamp(a.dt_min as u64, a.dt_max as u64) as u32,
        _ => a.dt_max,
    }
}

const CHUNK: usize = 4096;

/// The SDK's filter on one view lane: events go in with [`View::push`] in time order and come out of
/// [`View::flush`] when kept. Decisions depend only on earlier events, so batching changes nothing.
pub struct View<'a> {
    f: Filter<'a, 'a, u32>,
    mask: &'a [u32],
    pub mode: Mode,
    evs: Vec<EventCD>,
    keep: Vec<bool>,
    /// Counts of the filters this one replaced (a mask change builds a new filter).
    base: Counts,
    /// A fixed window (playback), else the adaptive one.
    fixed: Option<u32>,
}

impl<'a> View<'a> {
    pub fn new(state: &'a mut [u32], mask: &'a [u32], mode: Mode, base: Counts) -> Result<View<'a>, String> {
        let f = Filter::new(config(mode, mask), state).map_err(|e| format!("noise filter: {e:?}"))?;
        Ok(View { f, mask, mode, evs: Vec::with_capacity(CHUNK), keep: vec![false; CHUNK], base, fixed: None })
    }

    /// A window fixed at `dt` microseconds (`None`: adaptive again); the queue must be flushed first.
    pub fn set_fixed(&mut self, dt: Option<u32>) {
        if dt != self.fixed && self.f.configure(config_w(self.mode, self.mask, dt)).is_ok() {
            self.fixed = dt;
        }
    }

    /// The fixed window, when one is set.
    pub fn fixed(&self) -> Option<u32> {
        self.fixed
    }

    /// Forgets every neighbour and the adaptive history, as a new filter would (a new source, a seek); counts stay.
    pub fn fresh(&mut self) {
        let off = Config { roi: ROI, mask: None, baf: None };
        let _ = self.f.configure(off);
        let _ = self.f.configure(config_w(self.mode, self.mask, self.fixed));
        self.f.reset();
    }

    /// A new mode over the same mask; the adaptive window's history carries over between Clean and Max clean.
    pub fn set_mode(&mut self, mode: Mode, out: &mut impl FnMut(u16, u16, u8, i64)) {
        if mode == self.mode {
            return;
        }
        self.flush(out);
        if self.f.configure(config_w(mode, self.mask, self.fixed)).is_ok() {
            self.mode = mode;
        }
    }

    /// Queues one event; true when the queue is full and must be flushed.
    #[inline(always)]
    pub fn push(&mut self, x: u16, y: u16, p: u8, t: i64) -> bool {
        self.evs.push(EventCD { x, y, p: p as i16, t });
        self.evs.len() >= CHUNK
    }

    /// Filters the queued events and hands each kept one to `out`.
    pub fn flush(&mut self, out: &mut impl FnMut(u16, u16, u8, i64)) {
        let n = self.evs.len();
        if n == 0 {
            return;
        }
        if self.f.run(&self.evs, &mut self.keep[..n]).is_err() {
            self.keep[..n].fill(true);
        }
        for (e, &k) in self.evs.iter().zip(&self.keep[..n]) {
            if k {
                out(e.x, e.y, e.p as u8, e.t);
            }
        }
        self.evs.clear();
    }

    /// Data was lost before the next event (flush first).
    pub fn gap(&mut self) {
        self.f.gap();
    }
    /// A new clock (a seek, a camera restart; flush first).
    pub fn reset(&mut self) {
        self.f.reset();
    }
    pub fn counts(&self) -> Counts {
        add(self.base, self.f.counts())
    }
    /// The window the next event gets, when the mode has a filter.
    pub fn dt_us(&self) -> Option<u32> {
        self.mode.baf().map(|_| self.f.dt())
    }
}

pub fn add(a: Counts, b: Counts) -> Counts {
    let mut sum = Counts::default();
    sum.admitted = a.admitted + b.admitted;
    sum.kept = a.kept + b.kept;
    sum.outside_roi = a.outside_roi + b.outside_roi;
    sum.masked = a.masked + b.masked;
    sum.unsupported = a.unsupported + b.unsupported;
    sum.unsupported_uncertain = a.unsupported_uncertain + b.unsupported_uncertain;
    sum.undeclared_resets = a.undeclared_resets + b.undeclared_resets;
    sum
}

/// What a view lane follows: the noise generation, the mode and the mask it filters with.
pub struct Follow {
    pub gen: u64,
    pub mode: Mode,
    pub mask: Option<Arc<Mask>>,
    /// The saved mask whatever the picture and "Mute stuck pixels" say (the motion trigger leaves it out).
    pub saved: Option<Arc<Mask>>,
}

impl Follow {
    pub fn read(sh: &Shared) -> Follow {
        let n = lock(&sh.noise);
        Follow { gen: sh.noise_gen.load(std::sync::atomic::Ordering::Relaxed), mode: n.mode, mask: n.view_mask(), saved: n.mask.clone() }
    }
    /// Whether `next` needs a new filter (a different mask) rather than a new mode.
    pub fn mask_changed(&self, next: &Follow) -> bool {
        match (&self.mask, &next.mask) {
            (None, None) => false,
            (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(v: &mut View, ev: &[(u16, u16, i64)]) -> Vec<(u16, u16, i64)> {
        let mut out = Vec::new();
        for &(x, y, t) in ev {
            if v.push(x, y, 1, t) {
                v.flush(&mut |x, y, _, t| out.push((x, y, t)));
            }
        }
        v.flush(&mut |x, y, _, t| out.push((x, y, t)));
        out
    }

    /// A still scene: one hot pixel firing every 2 ms, a masked pixel, sparse lone noise; then a bar sweeping right.
    fn scene() -> Vec<(u16, u16, i64)> {
        let mut ev = Vec::new();
        for k in 0..2000i64 {
            let t = 1_000 + k * 1_000;
            if k % 2 == 0 {
                ev.push((100, 100, t)); // hot pixel, no neighbours
            }
            if k % 3 == 0 {
                ev.push((10, 10, t)); // muted on the sensor and in software
            }
            if k % 50 == 0 {
                ev.push(((k * 37 % 300) as u16 + 5, (k * 53 % 300) as u16 + 5, t)); // lone noise
            }
        }
        // a vertical bar 4 px tall sweeping one column per 500 us
        for c in 0..200i64 {
            for r in 0..4u16 {
                ev.push((50 + c as u16, 200 + r, 2_002_000 + c * 500 + r as i64));
            }
        }
        ev.sort_by_key(|e| e.2);
        ev
    }

    #[test]
    fn filter_counts_close_and_hide_noise_not_motion() {
        let m = Mask::new(vec![(10, 10)], "t.npy".into(), Value::Null);
        let mut b = Bufs::default();
        b.set_mask(Some(&m));
        let ev = scene();
        let bar = ev.iter().filter(|e| e.1 >= 200 && e.1 < 204 && e.0 >= 50).count();
        for (mode, min_bar_kept) in [(Mode::Clean, 0.95), (Mode::Max, 0.90)] {
            let mut v = View::new(&mut b.state, &b.mask, mode, Counts::default()).unwrap();
            let kept = run(&mut v, &ev);
            let c = v.counts();
            assert!(c.closes(), "{mode:?}: admitted {} != kept + excluded", c.admitted);
            assert_eq!(c.admitted, ev.len() as u64);
            assert_eq!(c.kept, kept.len() as u64);
            assert_eq!(c.masked, 667, "{mode:?}: every event of the muted pixel");
            assert!(!kept.iter().any(|e| (e.0, e.1) == (100, 100)), "{mode:?}: the lone hot pixel is never supported");
            assert!(!kept.iter().any(|e| (e.0, e.1) == (10, 10)));
            let bar_kept = kept.iter().filter(|e| e.1 >= 200 && e.1 < 204 && e.0 >= 50).count();
            assert!(bar_kept as f64 >= min_bar_kept * bar as f64, "{mode:?}: bar kept {bar_kept} of {bar}");
            drop(v);
        }
        let mut v = View::new(&mut b.state, &b.mask, Mode::All, Counts::default()).unwrap();
        let kept = run(&mut v, &ev);
        assert_eq!(kept.len(), ev.len(), "Show everything keeps every event");
        assert_eq!(v.counts().kept, ev.len() as u64);
        assert_eq!(v.dt_us(), None);
    }

    #[test]
    fn batching_does_not_change_decisions() {
        let m = Mask::new(vec![(10, 10)], "t.npy".into(), Value::Null);
        let mut b = Bufs::default();
        b.set_mask(Some(&m));
        let ev = scene();
        let one = {
            let mut v = View::new(&mut b.state, &b.mask, Mode::Clean, Counts::default()).unwrap();
            let mut out = Vec::new();
            for &(x, y, t) in &ev {
                v.push(x, y, 1, t);
                v.flush(&mut |x, y, _, t| out.push((x, y, t)));
            }
            out
        };
        let mut v = View::new(&mut b.state, &b.mask, Mode::Clean, Counts::default()).unwrap();
        assert_eq!(run(&mut v, &ev), one);
    }

    #[test]
    fn mode_change_keeps_counting() {
        let mut b = Bufs::default();
        let ev = scene();
        let mut v = View::new(&mut b.state, &b.mask, Mode::Clean, Counts::default()).unwrap();
        let mut out = Vec::new();
        let half = ev.len() / 2;
        for &(x, y, t) in &ev[..half] {
            v.push(x, y, 1, t);
        }
        v.set_mode(Mode::All, &mut |x, y, _, t| out.push((x, y, t)));
        for &(x, y, t) in &ev[half..] {
            v.push(x, y, 1, t);
        }
        v.flush(&mut |x, y, _, t| out.push((x, y, t)));
        let c = v.counts();
        assert!(c.closes());
        assert_eq!(c.admitted, ev.len() as u64);
        assert!(out.len() >= ev.len() - half, "after the switch every event is kept");
    }

    #[test]
    fn mask_rows_and_words_agree() {
        let m = Mask::new(vec![(0, 0), (31, 0), (32, 0), (319, 319), (5, 7), (5, 7), (400, 1)], "t.npy".into(), Value::Null);
        assert_eq!(m.xy.len(), 5, "deduplicated, out-of-range dropped");
        let r = rows(Some(&m));
        assert_eq!(r[0][0], !(1 | 1 << 31));
        assert_eq!(r[0][1], !1);
        assert_eq!(r[319][9], !(1 << 31));
        assert_eq!(r[7][0], !(1 << 5));
        assert_eq!(r[1], [u32::MAX; 10]);
        assert_eq!(rows(None), vec![[u32::MAX; 10]; H]);
        for &(x, y) in &m.xy {
            let i = y as usize * W + x as usize;
            assert_eq!(m.words[i / 32] >> (i % 32) & 1, 1);
        }
        assert_eq!(m.words.iter().map(|w| w.count_ones()).sum::<u32>(), 5);
    }

    #[test]
    fn npy_round_trip_and_old_format() {
        let xy = vec![(112, 0), (169, 0), (319, 319)];
        let b = write_npy(&xy);
        assert_eq!((b.len() - xy.len() * 8) % 64, 0, "header aligned to 64 bytes");
        assert_eq!(read_npy(&b).unwrap(), xy);
        // the old viewer's file: int32, header 118 bytes after the 10-byte preamble
        let mut old = b"\x93NUMPY\x01\x00v\x00".to_vec();
        let mut h = "{'descr': '<i4', 'fortran_order': False, 'shape': (2, 2), }".to_string();
        while h.len() < 117 {
            h.push(' ');
        }
        h.push('\n');
        old.extend_from_slice(h.as_bytes());
        for v in [112i32, 0, 169, 0] {
            old.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(read_npy(&old).unwrap(), vec![(112, 0), (169, 0)]);
        assert!(read_npy(b"\x93NUMPY\x01\x00").is_err());
        let mut bad = write_npy(&[(1, 2)]);
        let n = bad.len();
        bad[n - 4..].copy_from_slice(&999i32.to_le_bytes());
        assert!(read_npy(&bad).is_err(), "a pixel outside the sensor is refused");
        assert_eq!(read_npy(&write_npy(&[])).unwrap(), vec![]);
    }

    /// The span starts only at a RAW packet with sensor time after the confirmed boundary, in that
    /// packet's clock epoch; frames lost in a packet's evidence, or a new epoch, end a started span; frames decoded from
    /// a cleared time base are counted for the result (live, the GenX320 reports several a second).
    #[test]
    fn learn_starts_on_timed_raw_data_after_the_boundary_and_ends_on_evidence() {
        let mut l = Learner::armed(1, 1, 10);
        assert!(!l.begin(10, true, Some(5_000), 0), "the boundary packet itself");
        assert!(!l.begin(11, false, Some(5_000), 0), "a control packet");
        assert!(!l.begin(12, true, None, 0), "a packet without sensor time");
        assert!(!l.started() && l.progress(i64::MIN) == 0.0, "no span from a sentinel time");
        assert_eq!(l.evidence(0, true, 1), None, "evidence before the span breaks nothing");
        assert_eq!(l.resyncs, 0);
        assert!(l.begin(13, true, Some(5_000), 2));
        assert!(!l.begin(14, true, Some(9_000), 2), "it starts once");
        assert_eq!((l.from, l.epoch), (5_000 + LEARN_SKIP_US, 2));
        assert_eq!(l.evidence(2, false, 0), None);
        assert_eq!((l.evidence(2, false, 3), l.evidence(2, false, 4), l.resyncs), (None, None, 7), "time-base resyncs are counted, not fatal");
        assert_eq!(l.evidence(3, false, 0), Some("the sensor clock restarted"));
        assert_eq!(l.evidence(2, true, 0), Some("the camera lost frames while it counted"));
    }

    #[test]
    fn learn_decides_by_rate() {
        let mut c = vec![0u32; N];
        c[5] = 1000; // 100 ev/s over 10 s: muted
        c[6] = 500; // 50 ev/s: not above the threshold
        c[7] = 20;
        let (xy, before, after) = decide(&c, 10.0);
        assert_eq!(xy, vec![(5, 0)]);
        assert_eq!(before, 152.0);
        assert_eq!(after, 52.0);
        let mut l = Learner::new(1, 1_000);
        l.add(1, 1, 1_000); // at `from`: not counted
        l.add(1, 1, 1_001);
        l.add(1, 1, 1_000 + LEARN_US);
        l.add(1, 1, 1_001 + LEARN_US); // after `to`
        l.add(400, 1, 2_000);
        assert_eq!(l.events, 2);
        assert_eq!(l.counts[W + 1], 2);
        assert_eq!(group(1_234_567), "1,234,567");
        assert_eq!(group(12), "12");
    }

    #[test]
    fn afk_registers_match_genx_hw() {
        // genx_hw.py afk_enable with its defaults (50 to 520 Hz, duty 50 %, start 6, stop 4, band-stop):
        // min_p 15, max_p 156, timeout min(7060 - 4, 4095), idc round(8.0) = 8
        let (inval, period, param) = Afk::default().regs();
        assert_eq!(inval, 4 | 4095 << 12 | 5 << 24);
        assert_eq!(period, 15 | 156 << 8 | 8 << 16);
        assert_eq!(param, 4 | 6 << 3);
        // 100 to 140 Hz, duty 25 %, band-pass: min_p 55, max_p 78, inv 7840 - 4 capped at 4095, idc 12
        let a = Afk { on: true, low_hz: 100, high_hz: 140, duty_pct: 25.0, start: 2, stop: 1, band_stop: false };
        let (_, period, param) = a.regs();
        assert_eq!(period, 55 | 78 << 8 | 12 << 16);
        assert_eq!(param, 1 | 2 << 3 | 1 << 6);
        assert!(Afk::default().merged(&json!({ "low_hz": 300, "high_hz": 200 })).is_err());
        assert!(Afk::default().merged(&json!({ "start": 9 })).is_err());
        assert_eq!(Afk::default().merged(&json!({ "on": true, "duty_pct": 30 })).unwrap().duty_pct, 30.0);
    }

    /// The done-check on a motion recording, through Studio's own reader and filter: `STUDIO_NOISE_RAW=hand_wave2.raw
    /// STUDIO_NOISE_MASK=hot_gt50.npy cargo test --release -- --ignored --nocapture moving_region`. The moving region
    /// does not depend on any filter: per 33 ms window, a
    /// 10 x 10 cell moves when its count passes its still-scene mean (seconds 1 to 7) + 6 sigma + 8; flagged cells
    /// grow by one cell. Scored from 7.6 s to the end; the still noise from 4 to 7 s.
    #[test]
    #[ignore]
    fn moving_region_share_kept() {
        use crate::player::{Cursor, RawCursor};
        let Ok(raw) = std::env::var("STUDIO_NOISE_RAW") else { return };
        let mask = std::env::var("STUDIO_NOISE_MASK").ok().map(|m| Mask::new(read_npy(&std::fs::read(m).unwrap()).unwrap(), "m.npy".into(), Value::Null));
        let read = || {
            let mut c = RawCursor::open(Path::new(&raw)).unwrap();
            let t0 = c.span().0;
            c.seek(t0);
            let mut ev = Vec::new();
            c.feed(i64::MAX, &mut |x, y, p, t| ev.push((x, y, p, t - t0)));
            ev
        };
        let ev = read();
        let (s0, s1, m0) = (1_000_000i64, 7_000_000i64, 7_600_000i64);
        let win = 33_000i64;
        let cell = |x: u16, y: u16| (y as usize / 10) * 32 + x as usize / 10;
        let nw = (ev.last().unwrap().3 / win + 1) as usize;
        let mut base = vec![0f64; 1024];
        let mut cnt = vec![0u32; nw * 1024];
        for &(x, y, _, t) in &ev {
            if (s0..s1).contains(&t) {
                base[cell(x, y)] += 1.0;
            }
            cnt[(t / win) as usize * 1024 + cell(x, y)] += 1;
        }
        let mu: Vec<f64> = base.iter().map(|b| b / ((s1 - s0) as f64 * 1e-6) * win as f64 * 1e-6).collect();
        let mut inside = vec![false; nw * 1024];
        for w in 0..nw {
            for cy in 0..32i32 {
                for cx in 0..32i32 {
                    let k = (cy * 32 + cx) as usize;
                    if cnt[w * 1024 + k] as f64 > mu[k] + 6.0 * mu[k].sqrt() + 8.0 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                let (ny, nx) = (cy + dy, cx + dx);
                                if (0..32).contains(&ny) && (0..32).contains(&nx) {
                                    inside[w * 1024 + (ny * 32 + nx) as usize] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let is_in = |x: u16, y: u16, t: i64| inside[(t / win) as usize * 1024 + cell(x, y)];
        let span_m = (ev.last().unwrap().3 - m0) as f64 * 1e-6;
        let raw_in = ev.iter().filter(|e| e.3 >= m0 && is_in(e.0, e.1, e.3)).count();
        let raw_still = ev.iter().filter(|e| (4_000_000..s1).contains(&e.3)).count();
        println!("file {raw}: {} events, motion {:.1} s, inside {raw_in} events, still noise {:.0} ev/s", ev.len(), span_m, raw_still as f64 / 3.0);
        let mut b = Bufs::default();
        b.set_mask(mask.as_ref());
        for mode in [Mode::All, Mode::Clean, Mode::Max] {
            let mut v = View::new(&mut b.state, &b.mask, mode, Counts::default()).unwrap();
            let (mut k_in, mut k_still, mut k_all) = (0usize, 0usize, 0usize);
            let mut tally = |x: u16, y: u16, t: i64| {
                k_all += 1;
                if t >= m0 && is_in(x, y, t) {
                    k_in += 1;
                }
                if (4_000_000..s1).contains(&t) {
                    k_still += 1;
                }
            };
            for &(x, y, p, t) in &ev {
                if v.push(x, y, p, t) {
                    v.flush(&mut |x, y, _, t| tally(x, y, t));
                }
            }
            v.flush(&mut |x, y, _, t| tally(x, y, t));
            let c = v.counts();
            assert!(c.closes());
            println!(
                "{:16} mask {:5} px: inside kept {:.3} ({k_in} of {raw_in}), still noise {:.0} ev/s ({:.1}x lower), kept {k_all} of {}, dt now {:?} us",
                mode.label(),
                mask.as_ref().filter(|_| mode.masked()).map_or(0, |m| m.xy.len()),
                k_in as f64 / raw_in as f64,
                k_still as f64 / 3.0,
                raw_still as f64 / k_still.max(1) as f64,
                ev.len(),
                v.dt_us()
            );
        }
    }

    #[test]
    fn persist_round_trip() {
        let dir = crate::test_root().join(format!("studio_noise_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let masks = dir.join("masks");
        save_mask(&masks, "mask_a.npy", &[(3, 4), (5, 6)], &json!({ "pixels": 2 })).unwrap();
        let p = json!({ "mode": "max", "mask": "mask_a.npy", "undo": null, "afk": { "on": true, "low_hz": 100 } });
        let (n, changed) = Noise::load(&dir, Some(&p), true);
        assert!(!changed);
        assert_eq!(n.mode, Mode::Max);
        assert_eq!(n.mask.as_ref().unwrap().xy, vec![(3, 4), (5, 6)]);
        assert_eq!(n.mask.as_ref().unwrap().info["pixels"], 2);
        assert!(matches!(n.undo, Some(None)), "undo back to no mask");
        assert!(n.afk.on && n.afk.low_hz == 100);
        let q = n.persist();
        assert_eq!(q["mask"], "mask_a.npy");
        assert_eq!(q["undo"], Value::Null);
        assert!(q.as_object().unwrap().contains_key("undo"));
        // a file name with a path is refused
        let (n2, _) = Noise::load(&dir, Some(&json!({ "mask": "../x.npy" })), false);
        assert!(n2.mask.is_none() && n2.result.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn npy_with_more_pixels_than_the_sensor_is_refused_before_it_is_read() {
        let mut hdr = format!("{{'descr': '<i4', 'fortran_order': False, 'shape': ({}, 2), }}", N + 1);
        while (10 + hdr.len() + 1) % 64 != 0 {
            hdr.push(' ');
        }
        hdr.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        b.extend_from_slice(hdr.as_bytes());
        let e = read_npy(&b).unwrap_err();
        assert!(e.contains("more than the sensor"), "{e}");
        // a header length past the end of the file
        let mut cut = b"\x93NUMPY\x01\x00".to_vec();
        cut.extend_from_slice(&u16::MAX.to_le_bytes());
        assert!(read_npy(&cut).is_err());
    }

    #[test]
    fn learn_adds_to_the_mask_in_force_and_undo_keeps_the_one_before() {
        let dir = crate::test_root().join(format!("studio_learn_union_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sh = Shared::new(dir.clone(), true);
        let old = Arc::new(Mask::new(vec![(1, 0), (2, 0)], "a.npy".into(), json!({})));
        lock(&sh.noise).mask = Some(old.clone());
        let id = lock(&sh.noise).new_learn();
        let mut l = Learner::new(id, 0);
        let hot = (LEARN_RATE * LEARN_US as f64 / 1e6) as u32 + 10;
        for _ in 0..hot {
            l.add(5, 0, 1); // noisy
            l.add(2, 0, 1); // already muted, still noisy
        }
        l.add(9, 9, 1); // quiet
        finish(&sh, l);
        let n = lock(&sh.noise);
        let mut xy = n.mask.as_ref().unwrap().xy.clone();
        xy.sort();
        assert_eq!(xy, vec![(1, 0), (2, 0), (5, 0)], "the old mask plus the new pixels");
        assert_eq!(n.mask.as_ref().unwrap().info["added"], 1);
        assert_eq!(n.mask.as_ref().unwrap().info["kept_from"], "a.npy");
        assert!(matches!(&n.undo, Some(Some(m)) if m.xy == old.xy), "Undo goes back to the mask before");
        assert_eq!(n.mode, Mode::Clean);
        assert!(n.learn.is_none());
        assert!(n.result.as_ref().unwrap()["message"].as_str().unwrap().contains("(1 new)"));
        drop(n);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A Learn noise cancelled before it ends writes no mask, and a full disk refuses before any file.
    #[test]
    fn a_cancelled_or_refused_learn_writes_no_mask() {
        let dir = crate::test_root().join(format!("studio_learn_refused_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sh = Shared::new(dir.clone(), true);
        let mdir = lock(&sh.noise).dir.clone();
        let files = || std::fs::read_dir(&mdir).map_or(0, |d| d.filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().starts_with("mask_")).count());
        let hot = (LEARN_RATE * LEARN_US as f64 / 1e6) as u32 + 10;
        let learner = |id| {
            let mut l = Learner::new(id, 0);
            (0..hot).for_each(|_| l.add(5, 0, 1));
            l
        };
        let id = lock(&sh.noise).new_learn();
        lock(&sh.noise).learn = None; // cancelled
        finish(&sh, learner(id));
        assert_eq!(files(), 0, "a cancelled Learn noise wrote a mask");
        let id = lock(&sh.noise).new_learn();
        finish_with(&sh, learner(id), Err("The disk is full".into()));
        assert_eq!(files(), 0, "a full disk let Learn noise write a mask");
        let n = lock(&sh.noise);
        assert!(n.mask.is_none() && n.learn.is_none());
        assert!(n.result.as_ref().unwrap()["message"].as_str().unwrap().contains("disk is full"));
        drop(n);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Learned masks are bounded; the mask in force and the Undo mask stay whatever their age.
    #[test]
    fn learned_masks_are_bounded_and_the_ones_in_use_stay() {
        let dir = crate::test_root().join(format!("studio_mask_prune_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sh = Shared::new(dir.clone(), true);
        let mdir = lock(&sh.noise).dir.clone();
        let name = |k: usize| format!("mask_20261021T1400{k:02}Z.npy");
        for k in 0..20 {
            save_mask(&mdir, &name(k), &[(1, 1)], &json!({})).unwrap();
        }
        {
            let mut n = lock(&sh.noise);
            n.mask = Some(Arc::new(Mask::new(vec![(1, 1)], name(0), json!({}))));
            n.undo = Some(Some(Arc::new(Mask::new(vec![(1, 1)], name(1), json!({})))));
        }
        prune_masks(&sh);
        let mut left: Vec<String> = std::fs::read_dir(&mdir).unwrap().filter_map(|e| e.ok()?.file_name().into_string().ok()).filter(|f| f.ends_with(".npy")).collect();
        left.sort();
        let mut want: Vec<String> = [0, 1].into_iter().chain(20 - MASKS_KEPT..20).map(name).collect();
        want.sort();
        assert_eq!(left, want);
        let sidecars = std::fs::read_dir(&mdir).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().ends_with(".json")).count();
        assert_eq!(sidecars, want.len(), "each sidecar goes with its mask");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_mask_state_follows_camera_starts_and_confirmed_writes() {
        let dir = crate::test_root().join(format!("studio_mask_state_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (mut n, _) = Noise::load(&dir, None, true);
        assert_eq!(n.mask_state(), "waiting", "no camera yet");
        n.camera(1, true);
        assert_eq!(n.mask_state(), "writing");
        n.held = Some(Held { rev: n.rev, cam: 1, mask: None, utc: String::new() });
        assert_eq!(n.mask_state(), "cleared");
        // a new mask is wanted: the confirmed write of the old one no longer applies it
        n.mask = Some(Arc::new(Mask::new(vec![(3, 3)], "b.npy".into(), json!({}))));
        n.want_changed();
        assert_eq!(n.mask_state(), "writing");
        assert!(n.clip_meta()["mask"].is_null(), "a recording names only a mask the sensor confirmed");
        assert_eq!(n.clip_meta()["mask_confirmed"], false);
        n.held = Some(Held { rev: n.rev, cam: 1, mask: n.mask.clone(), utc: String::new() });
        assert_eq!(n.mask_state(), "applied");
        assert_eq!(n.clip_meta()["mask"]["pixels"], 1);
        assert_eq!(n.clip_meta()["mask_confirmed"], true);
        // the camera stops and starts again: the sensor lost the mask
        n.camera(1, false);
        assert_eq!(n.mask_state(), "waiting");
        assert!(n.clip_meta()["mask"].is_null());
        n.camera(2, true);
        assert_eq!(n.mask_state(), "writing");
        // a failed write of this revision in this camera start
        n.sensor = json!({ "state": "failed", "rev": n.rev, "cam": 2 });
        assert_eq!(n.mask_state(), "failed");
        n.want_changed();
        assert_eq!(n.mask_state(), "writing", "a newer revision is written again");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_playback_window_is_a_function_of_the_playhead_and_its_source_rates() {
        // 100 ms bins: 1,000,000 events/s for 5 s, then 300,000 events/s
        let bins: Vec<u32> = (0..150).map(|k| if k < 50 { 100_000 } else { 30_000 }).collect();
        let active = N as u64;
        let w = |t: i64| playback_dt(0, &bins, 100_000, t, active);
        assert_eq!(w(500_000), ADAPTIVE.dt_max, "no complete second before the playhead");
        assert_eq!(w(3_500_000), 5_120, "k x active / 1,000,000");
        assert_eq!(w(11_500_000), 17_066, "the quietest of the ten seconds before: k x active / 300,000");
        assert_eq!(w(11_500_000), w(11_500_000));
        // a playhead past the tape: only the seconds the tape covers count
        assert_eq!(w(15_200_000), 17_066);
        assert_eq!(playback_dt(0, &[], 100_000, 3_000_000, active), ADAPTIVE.dt_max);
    }
}
