//! The render core shared by the live view and the player: a bounded, time-ordered ring of decoded events, per-pixel
//! state applied only up to the render time T (so no event after T is ever drawn), and the 8-bit display planes
//! (mapped on the browser side through the active colour table).

use crate::views::{self, Rhythm, ViewsCfg};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Write;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// `last_*` of a pixel that never fired.
pub const NEVER: i64 = i64::MIN / 4;
/// Decoded events kept for windows, tiles and seeks: 2 M events (2 s at 1 M ev/s, 24 MB).
pub const RING: usize = 1 << 21;
const MASK: usize = RING - 1;

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Polarity,
    TimeSurface,
    Count,
    Motion,
    Rhythm,
    Spacetime,
    Voxel,
}

impl Mode {
    /// The `mode` byte of the frame header (0=polarity, 1=time surface, 2=count).
    pub fn code(self) -> u8 {
        match self {
            Mode::Polarity => 0,
            Mode::TimeSurface => 1,
            Mode::Count => 2,
            Mode::Motion => 4,
            Mode::Rhythm => 5,
            Mode::Spacetime => 6,
            Mode::Voxel => 7,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Mode::Polarity => "polarity",
            Mode::TimeSurface => "time_surface",
            Mode::Count => "count",
            Mode::Motion => "motion",
            Mode::Rhythm => "rhythm",
            Mode::Spacetime => "spacetime",
            Mode::Voxel => "voxel",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pol {
    Both,
    On,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct Orient {
    pub fx: i8,
    pub fy: i8,
    pub rot: u8,
}

impl Orient {
    pub fn plain() -> Orient {
        Orient { fx: 1, fy: 1, rot: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderCfg {
    pub mode: Mode,
    pub polarity: Pol,
    pub window_us: u32,
    pub decay_tau_us: u32,
    pub count_max: u32,
    pub display_hz: u32,
    pub motion_events: u32,
    pub rhythm_window_us: u32,
    pub spacetime_depth_us: u32,
    pub voxel_window_us: u32,
    /// A window shorter than one display period fades out over the rest of the period instead of going dark.
    pub afterglow: bool,
    pub orient: Orient,
}

/// Windows of this length or less show no fading trail unless explicitly enabled.
pub const AFTERGLOW_MIN_WINDOW_US: u32 = 5_000;

impl Default for RenderCfg {
    fn default() -> Self {
        RenderCfg {
            mode: Mode::Polarity,
            polarity: Pol::Both,
            window_us: 33_000,
            decay_tau_us: 100_000,
            count_max: 8,
            display_hz: 60,
            motion_events: 20_000,
            rhythm_window_us: 2_000_000,
            spacetime_depth_us: 500_000,
            voxel_window_us: 40_000,
            afterglow: true,
            orient: Orient::plain(),
        }
    }
}

/// Reads one number field of a partial-merge request, checked against its range.
pub fn num_field(v: &Value, k: &str, lo: f64, hi: f64) -> Result<Option<f64>, String> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => {
            let n = x.as_f64().ok_or(format!("{k} must be a number"))?;
            if !(n >= lo && n <= hi) {
                return Err(format!("{k} must be between {lo} and {hi}"));
            }
            Ok(Some(n))
        }
    }
}

impl RenderCfg {
    /// Partial merge of a JSON object (`PUT /render`): every field present is checked, then all apply.
    pub fn merged(&self, v: &Value) -> Result<RenderCfg, String> {
        let mut c = *self;
        if let Some(m) = v.get("mode") {
            c.mode = serde_json::from_value(m.clone()).map_err(|_| format!("mode {m} is not a known render mode"))?;
        }
        if let Some(p) = v.get("polarity") {
            c.polarity = serde_json::from_value(p.clone()).map_err(|_| format!("polarity {p} is not both, on or off"))?;
        }
        let set = |d: &mut u32, k: &str, lo: f64, hi: f64| -> Result<(), String> {
            if let Some(n) = num_field(v, k, lo, hi)? {
                *d = n.round() as u32;
            }
            Ok(())
        };
        set(&mut c.window_us, "window_us", 1_000.0, 1_000_000.0)?;
        set(&mut c.decay_tau_us, "decay_tau_us", 1_000.0, 1_000_000.0)?;
        set(&mut c.count_max, "count_max", 1.0, 255.0)?;
        set(&mut c.motion_events, "motion_events", 500.0, 200_000.0)?;
        set(&mut c.rhythm_window_us, "rhythm_window_us", 250_000.0, 4_000_000.0)?;
        set(&mut c.spacetime_depth_us, "spacetime_depth_us", 20_000.0, 2_000_000.0)?;
        set(&mut c.voxel_window_us, "voxel_window_us", 4_000.0, 1_000_000.0)?;
        if let Some(n) = num_field(v, "display_hz", 5.0, 60.0)? {
            c.display_hz = [5, 10, 15, 20, 30, 60].into_iter().find(|&h| h as f64 >= n).unwrap_or(60);
        }
        match v.get("afterglow").and_then(Value::as_bool) {
            Some(b) => c.afterglow = b,
            None if v.get("window_us").is_some() => c.afterglow = c.window_us > AFTERGLOW_MIN_WINDOW_US,
            None => {}
        }
        if let Some(o) = v.get("orient") {
            let fx = o.get("fx").and_then(Value::as_i64).unwrap_or(c.orient.fx as i64);
            let fy = o.get("fy").and_then(Value::as_i64).unwrap_or(c.orient.fy as i64);
            let rot = o.get("rot").and_then(Value::as_i64).unwrap_or(c.orient.rot as i64);
            if !matches!(fx, -1 | 1) || !matches!(fy, -1 | 1) || !(0..=3).contains(&rot) {
                return Err("orient needs fx and fy of 1 or -1 and rot 0 to 3".into());
            }
            c.orient = Orient { fx: fx as i8, fy: fy as i8, rot: rot as u8 };
        }
        Ok(c)
    }

    pub fn period_us(&self) -> i64 {
        1_000_000 / self.display_hz.max(1) as i64
    }

    /// How far back events matter for this picture: what a seek replays and what the player feeds after a jump.
    pub fn lookback_us(&self) -> i64 {
        let p = self.period_us();
        let need = match self.mode {
            Mode::Polarity => self.window_us as i64 + p,
            Mode::Count => self.window_us as i64,
            Mode::TimeSurface => 6 * self.decay_tau_us as i64,
            Mode::Motion => 2_000_000,
            Mode::Rhythm => self.rhythm_window_us as i64,
            Mode::Spacetime => self.spacetime_depth_us as i64,
            Mode::Voxel => self.voxel_window_us as i64,
        };
        need.clamp(1_000, 6_000_000)
    }
}

/// An 8-bit plane with its size and header bytes.
#[derive(Clone, Debug, Default)]
pub struct Plane {
    pub w: u16,
    pub h: u16,
    /// Header mode byte (2.4).
    pub mode: u8,
    /// Tile id (byte 39) on tile planes.
    pub tile: u8,
    pub pool: u8,
    pub data: Vec<u8>,
}

/// Raw deflate of `data`, kept only when at least 10% smaller.
pub fn deflate(data: &[u8]) -> Option<Vec<u8>> {
    let mut e = flate2::write::DeflateEncoder::new(Vec::with_capacity(data.len() / 8 + 64), flate2::Compression::fast());
    e.write_all(data).ok()?;
    let out = e.finish().ok()?;
    (out.len() * 10 < data.len() * 9).then_some(out)
}

/// One rendered display frame, immutable once published (INV13): the planes and the settings that drew them.
pub struct Frame {
    pub seq: u32,
    pub flags: u8,
    pub t_us: i64,
    pub t_arr_us: u64,
    pub cfg: RenderCfg,
    pub main: Plane,
    pub main_z: Option<Vec<u8>>,
    pub events_in_window: u64,
    /// ev/s total, ON, OFF over the last 100 ms of sensor time before T.
    pub rate: [u64; 3],
    pub paused: bool,
    /// Which source drew it: live, ring, clip, file.
    pub source: &'static str,
    /// Representations tiles (2.10), empty unless a client shows the page.
    pub tiles: Vec<Plane>,
    pub tiles_z: Vec<Option<Vec<u8>>>,
    pub tiles_info: Option<Value>,
    /// The view owner's generation when it was drawn (`Shared::set_owner`); its low byte is header byte 37.
    pub gen: u32,
}

/// The 40-byte header: kind, view, mode, enc, seq u32, T i64, arrival u64, send u64, w u16, h u16, flags, owner
/// generation (low byte), pool, tile.
#[allow(clippy::too_many_arguments)]
pub fn header(b: &mut Vec<u8>, kind: u8, view: u8, mode: u8, enc: u8, seq: u32, t: i64, arr: u64, send: u64, w: u16, h: u16, flags: u8, gen: u8, pool: u8, tile: u8) {
    b.extend_from_slice(&[kind, view, mode, enc]);
    b.extend_from_slice(&seq.to_le_bytes());
    b.extend_from_slice(&t.to_le_bytes());
    b.extend_from_slice(&arr.to_le_bytes());
    b.extend_from_slice(&send.to_le_bytes());
    b.extend_from_slice(&w.to_le_bytes());
    b.extend_from_slice(&h.to_le_bytes());
    b.extend_from_slice(&[flags, gen, pool, tile]);
}

impl Frame {
    /// Binary display frame wire format: 40-byte header, then the plane raw (enc 0) or raw deflate (enc 1).
    pub fn encode(&self, t_send_us: u64, deflate_ok: bool) -> Vec<u8> {
        let (enc, body): (u8, &[u8]) = match (&self.main_z, deflate_ok) {
            (Some(z), true) => (1, z),
            _ => (0, &self.main.data),
        };
        let mut b = Vec::with_capacity(40 + body.len());
        let p = &self.main;
        header(&mut b, 1, 0, p.mode, enc, self.seq, self.t_us, self.t_arr_us, t_send_us, p.w, p.h, self.flags, self.gen as u8, p.pool, 0);
        b.extend_from_slice(body);
        b
    }

    /// The Representations bundle (kind 3, one message for the 8 tiles of one tick): the 40-byte header, then per tile
    /// `tile u8, mode u8, enc u8, pool u8, w u16, h u16, len u32` and its payload.
    pub fn encode_tiles(&self, t_send_us: u64, deflate_ok: bool) -> Option<Vec<u8>> {
        if self.tiles.is_empty() {
            return None;
        }
        let mut b = Vec::with_capacity(40 + self.tiles.iter().map(|p| p.data.len() + 12).sum::<usize>());
        header(&mut b, 3, 2, self.tiles.len() as u8, 0, self.seq, self.t_us, self.t_arr_us, t_send_us, 0, 0, self.flags, self.gen as u8, 1, 0);
        for (i, p) in self.tiles.iter().enumerate() {
            let (enc, body): (u8, &[u8]) = match (self.tiles_z.get(i).and_then(|z| z.as_ref()), deflate_ok) {
                (Some(z), true) => (1, z),
                _ => (0, &p.data),
            };
            b.extend_from_slice(&[p.tile, p.mode, enc, p.pool]);
            b.extend_from_slice(&p.w.to_le_bytes());
            b.extend_from_slice(&p.h.to_le_bytes());
            b.extend_from_slice(&(body.len() as u32).to_le_bytes());
            b.extend_from_slice(body);
        }
        Some(b)
    }
}

/// Per-pixel state plus a bounded, time-ordered ring of recent events. Events enter the ring at once
/// ([`Accum::push`]); the per-pixel last times only take them when the render clock passes them ([`Accum::advance`]),
/// so a picture at T never shows an event after T.
pub struct Accum {
    pub w: usize,
    pub h: usize,
    pub last_on: Vec<i64>,
    pub last_off: Vec<i64>,
    pub ev_t: Vec<i64>,
    pub ev_ip: Vec<u32>,
    /// Events pushed since the start (absolute positions).
    total: u64,
    len: usize,
    /// Absolute position of the next event to apply to the per-pixel state.
    applied: u64,
    count: Vec<u16>,
    lut: Vec<u8>,
    pub out_of_range: u64,
    /// Sensor time of the newest pushed event.
    pub newest: i64,
}

impl Accum {
    pub fn new(w: usize, h: usize) -> Accum {
        let n = w * h;
        let lut = (0..4096).map(|k| (127.0 * (-6.0 * k as f64 / 4096.0).exp()).round() as u8).collect();
        Accum {
            w,
            h,
            last_on: vec![NEVER; n],
            last_off: vec![NEVER; n],
            ev_t: vec![0; RING],
            ev_ip: vec![0; RING],
            total: 0,
            len: 0,
            applied: 0,
            count: vec![0; n],
            lut,
            out_of_range: 0,
            newest: NEVER,
        }
    }

    /// A new time base (a seek, a camera restart): nothing before it is drawn again.
    pub fn clear(&mut self) {
        self.last_on.fill(NEVER);
        self.last_off.fill(NEVER);
        self.len = 0;
        self.applied = self.total;
        self.newest = NEVER;
    }

    #[inline(always)]
    pub fn push(&mut self, x: u16, y: u16, p: u8, t: i64) {
        let (x, y) = (x as usize, y as usize);
        if x >= self.w || y >= self.h {
            self.out_of_range += 1;
            return;
        }
        let k = (self.total as usize) & MASK;
        self.ev_t[k] = t;
        self.ev_ip[k] = ((y * self.w + x) as u32) << 1 | (p as u32 & 1);
        self.total += 1;
        if self.len < RING {
            self.len += 1;
        }
        if t > self.newest {
            self.newest = t;
        }
    }

    /// Ring slot of position `k` (0 = oldest kept).
    #[inline(always)]
    pub fn at(&self, k: usize) -> usize {
        ((self.total as usize).wrapping_sub(self.len).wrapping_add(k)) & MASK
    }

    /// Applies every pushed event with `t <= tt` to the per-pixel state (and the rhythm tracker when it runs).
    #[cfg(test)]
    pub fn advance(&mut self, tt: i64, rhythm: Option<&mut Rhythm>) {
        self.advance2(tt, rhythm, None);
    }

    /// [`Accum::advance`] feeding up to two rhythm trackers (the main view's and the tile's when their windows differ).
    pub fn advance2(&mut self, tt: i64, mut rhythm: Option<&mut Rhythm>, mut tile: Option<&mut Rhythm>) {
        let oldest = self.total - self.len as u64;
        let mut a = self.applied.max(oldest);
        while a < self.total {
            let k = (a as usize) & MASK;
            let t = self.ev_t[k];
            if t > tt {
                break;
            }
            let ip = self.ev_ip[k];
            let i = (ip >> 1) as usize;
            if ip & 1 == 1 {
                self.last_on[i] = t;
            } else {
                self.last_off[i] = t;
            }
            if let Some(r) = rhythm.as_deref_mut() {
                r.feed(i, (ip & 1) as u8, t);
            }
            if let Some(r) = tile.as_deref_mut() {
                r.feed(i, (ip & 1) as u8, t);
            }
            a += 1;
        }
        self.applied = a;
    }

    /// Ring position (0 = oldest) of the first event with `t > lo`.
    pub fn after(&self, lo: i64) -> usize {
        let (mut a, mut b) = (0usize, self.len);
        while a < b {
            let m = (a + b) / 2;
            if self.ev_t[self.at(m)] > lo {
                b = m;
            } else {
                a = m + 1;
            }
        }
        a
    }

    /// Events with `lo < t <= hi` as ring positions `[a, b)`, and whether the ring no longer reaches back to `lo`.
    pub fn span(&self, lo: i64, hi: i64) -> (usize, usize, bool) {
        let truncated = self.len == RING && self.ev_t[self.at(0)] > lo;
        (self.after(lo), self.after(hi), truncated)
    }

    #[inline(always)]
    fn pick(&self, pol: Pol, i: usize) -> (i64, u8) {
        match pol {
            Pol::Both => {
                if self.last_on[i] >= self.last_off[i] {
                    (self.last_on[i], 1)
                } else {
                    (self.last_off[i], 0)
                }
            }
            Pol::On => (self.last_on[i], 1),
            Pol::Off => (self.last_off[i], 0),
        }
    }

    /// Polarity (last event wins) at T with window W: lit at full strength inside the window; with the afterglow, a
    /// window shorter than one display period fades out over the rest of the period, so every event is on screen
    /// in at least one frame and the picture never blinks between sparse slices.
    pub fn polarity(&self, pol: Pol, t: i64, wnd: i64, glow: i64, out: &mut [u8]) {
        let pol = match pol {
            Pol::Both => unievent_show::Pol::Both,
            Pol::On => unievent_show::Pol::On,
            Pol::Off => unievent_show::Pol::Off,
        };
        unievent_show::polarity_plane(&self.last_on, &self.last_off, pol, t, wnd, glow, out);
    }

    pub fn time_surface(&self, pol: Pol, t: i64, tau: i64, out: &mut [u8]) {
        let six = 6 * tau.max(1);
        for (i, o) in out.iter_mut().enumerate() {
            let (lt, p) = self.pick(pol, i);
            *o = 0;
            if lt <= NEVER {
                continue;
            }
            let age = (t - lt).max(0);
            if age < six {
                let m = self.lut[(age * 4096 / six) as usize];
                if m != 0 {
                    *o = (p << 7) | m;
                }
            }
        }
    }

    /// Events per pixel in `(T - W, T]`, linear to `count_max`; returns the events counted.
    pub fn count_plane(&mut self, pol: Pol, t: i64, wnd: i64, cmax: u32, out: &mut [u8]) -> u64 {
        let (a, b, _) = self.span(t - wnd, t);
        self.count.fill(0);
        let mut n = 0u64;
        for k in a..b {
            let ip = self.ev_ip[self.at(k)];
            let p = (ip & 1) as u8;
            if (pol == Pol::On && p == 0) || (pol == Pol::Off && p == 1) {
                continue;
            }
            let i = (ip >> 1) as usize;
            self.count[i] = self.count[i].saturating_add(1);
            n += 1;
        }
        let cm = cmax.max(1);
        for (o, &k) in out.iter_mut().zip(&self.count) {
            *o = if k != 0 { ((127 * k as u32 + cm / 2) / cm).clamp(1, 127) as u8 } else { 0 };
        }
        n
    }

    /// Events per pixel in the window on a logarithmic scale against a running maximum (the Event count tile).
    pub fn count_log(&mut self, t: i64, wnd: i64, cmax: &mut f64, out: &mut [u8]) -> u64 {
        let (a, b, _) = self.span(t - wnd, t);
        self.count.fill(0);
        for k in a..b {
            let i = (self.ev_ip[self.at(k)] >> 1) as usize;
            self.count[i] = self.count[i].saturating_add(1);
        }
        let inv = 255.0 / (1.0 + cmax.max(3.0)).ln();
        let mut mx = 1u16;
        for (o, &c) in out.iter_mut().zip(&self.count) {
            if c == 0 {
                *o = 0;
                continue;
            }
            mx = mx.max(c);
            let ix = 46.0 + ((1.0 + c as f64).ln() * inv * 0.85).min(209.0);
            *o = ((ix / 255.0 * 127.0).round() as u8).clamp(1, 127);
        }
        *cmax = (*cmax * 0.92 + mx as f64 * 0.08).max(3.0);
        (b - a) as u64
    }

    /// Events, ON events, in `(lo, hi]`.
    pub fn rate_in(&self, lo: i64, hi: i64) -> (u64, u64) {
        let (a, b, _) = self.span(lo, hi);
        let mut on = 0u64;
        for k in a..b {
            on += (self.ev_ip[self.at(k)] & 1) as u64;
        }
        ((b - a) as u64, on)
    }
}

/// Everything one view needs to draw: the accumulator, the rhythm tracker, the views settings and their scratch.
pub struct Renderer {
    pub acc: Accum,
    pub rhythm: Option<Rhythm>,
    /// The Rhythm tile's own tracker, only while the main view shows Rhythm over a different window.
    pub rhythm_tile: Option<Rhythm>,
    pub vs: views::Scratch,
    pub count_cmax: f64,
}

/// The Representations tiles are drawn at most every this long: 30 per second on the Pi, where they cost up to half a
/// core at 60, while the main view stays at 60; every frame elsewhere.
pub const TILE_PERIOD: std::time::Duration = if cfg!(target_arch = "aarch64") { std::time::Duration::from_nanos(33_333_334) } else { std::time::Duration::ZERO };

/// Which source a renderer feeds; the frame says so.
impl Renderer {
    pub fn new(w: usize, h: usize) -> Renderer {
        Renderer { acc: Accum::new(w, h), rhythm: None, rhythm_tile: None, vs: views::Scratch::new(w, h), count_cmax: 4.0 }
    }

    /// Whether the tiles are due in this frame ([`TILE_PERIOD`]); when they are, the time is taken.
    pub fn tiles_due(&mut self, sh: &crate::state::Shared) -> bool {
        self.tiles_due_at(&sh.tile_deadline, std::time::Instant::now(), TILE_PERIOD)
    }

    /// Schedule from the actual draw time: lateness never shortens the next interval.
    pub fn tiles_due_at(&mut self, deadline: &Mutex<Option<std::time::Instant>>, now: std::time::Instant, period: std::time::Duration) -> bool {
        let mut due = lock(deadline);
        if due.is_some_and(|due| now < due) {
            return false;
        }
        *due = Some(now + period);
        true
    }

    pub fn clear(&mut self) {
        self.acc.clear();
        for r in [self.rhythm.as_mut(), self.rhythm_tile.as_mut()].into_iter().flatten() {
            r.reset();
        }
    }

    /// Starts or stops the rhythm tracker; a new one is fed from the events the ring still holds for its window.
    pub fn want_rhythm(&mut self, on: bool, win_us: i64, t: i64) {
        match (on, &mut self.rhythm) {
            (false, _) => self.rhythm = None,
            (true, Some(r)) if r.win_us == win_us => {}
            (true, _) => self.rhythm = Some(self.seeded(win_us, t)),
        }
    }

    /// Keeps the tile's own tracker on `win_us` (see [`Renderer::rhythm_tile`]).
    pub fn want_tile_rhythm(&mut self, win_us: i64, t: i64) {
        if !self.rhythm_tile.as_ref().is_some_and(|r| r.win_us == win_us) {
            self.rhythm_tile = Some(self.seeded(win_us, t));
        }
    }

    /// A rhythm tracker over `win_us`, fed from the events the ring still holds for that window.
    fn seeded(&self, win_us: i64, t: i64) -> Rhythm {
        let mut r = Rhythm::new(self.acc.w, self.acc.h, win_us);
        let (a, b, _) = self.acc.span(t - win_us.min(4_000_000), t);
        for k in a..b {
            let s = self.acc.at(k);
            let ip = self.acc.ev_ip[s];
            r.feed((ip >> 1) as usize, (ip & 1) as u8, self.acc.ev_t[s]);
        }
        r
    }

    pub fn advance(&mut self, t: i64) {
        self.acc.advance2(t, self.rhythm.as_mut(), self.rhythm_tile.as_mut());
    }

    /// The main view's plane at T in `c.mode`; returns the plane and the events in its window.
    pub fn main_plane(&mut self, c: &RenderCfg, t: i64) -> (Plane, u64) {
        self.main_plane_step(c, t, c.period_us())
    }

    /// As [`Self::main_plane`], for a frame `step` of sensor time after the last one: the afterglow covers the whole
    /// step, so an event between two frames is lit in at least one of them even when the clock corrects by a period.
    pub fn main_plane_step(&mut self, c: &RenderCfg, t: i64, step: i64) -> (Plane, u64) {
        let (w, h) = (self.acc.w, self.acc.h);
        let mut p = Plane { w: w as u16, h: h as u16, mode: c.mode.code(), tile: 0, pool: 1, data: vec![0; w * h] };
        let wnd = c.window_us as i64;
        let span = step.max(c.period_us());
        let glow = if c.afterglow && wnd < span { span - wnd } else { 0 };
        let n = match c.mode {
            Mode::Polarity => {
                self.acc.polarity(c.polarity, t, wnd, glow, &mut p.data);
                self.acc.rate_in(t - wnd, t).0
            }
            Mode::TimeSurface => {
                self.acc.time_surface(c.polarity, t, c.decay_tau_us as i64, &mut p.data);
                self.acc.rate_in(t - c.decay_tau_us as i64, t).0
            }
            Mode::Count => self.acc.count_plane(c.polarity, t, wnd, c.count_max, &mut p.data),
            Mode::Motion => views::motion(&self.acc, &mut self.vs, t, c.motion_events as usize, &mut p.data).0,
            Mode::Rhythm => {
                self.want_rhythm(true, c.rhythm_window_us as i64, t);
                let r = self.rhythm.as_mut().expect("rhythm on");
                r.paint(&self.acc, t, &mut p.data);
                r.steady as u64
            }
            Mode::Spacetime => {
                let s = 320usize.min(w.max(h));
                p = Plane { w: s as u16, h: s as u16, mode: 6, tile: 0, pool: 1, data: vec![0; s * s] };
                views::spacetime(&self.acc, t, c.spacetime_depth_us as i64, s, c.orient, 25_000, &mut p.data).1
            }
            Mode::Voxel => {
                let (pl, n) = views::voxel(&self.acc, &mut self.vs, t, c.voxel_window_us as i64, 160);
                p = pl;
                p.mode = 7;
                n
            }
        };
        (p, n)
    }

    /// The eight Representations tiles at T, each sized for a tile of `px` device pixels.
    pub fn tiles(&mut self, v: &ViewsCfg, c: &RenderCfg, t: i64, px: usize) -> (Vec<Plane>, Value) {
        views::tiles(self, v, c, t, px)
    }
}

/// Process CPU and memory from `/proc` (Linux); `None` elsewhere.
pub struct Cpu {
    last: Option<(std::time::Instant, f64)>,
    pub pct_all: Option<f64>,
    pub pct_core: Option<f64>,
    pub rss_mb: Option<f64>,
    pub cores: usize,
    /// RSS samples (minute, MB) of the last 10 minutes, for the trend word.
    samples: std::collections::VecDeque<(f64, f64)>,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    pub fn new() -> Cpu {
        Cpu { last: None, pct_all: None, pct_core: None, rss_mb: None, cores: std::thread::available_parallelism().map_or(1, |n| n.get()), samples: Default::default() }
    }
    #[cfg(target_os = "linux")]
    pub fn sample(&mut self, t_s: f64) {
        let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as f64;
        let cpu_s = std::fs::read_to_string("/proc/self/stat").ok().and_then(|s| {
            let rest = s.rsplit_once(") ")?.1;
            let f: Vec<&str> = rest.split_whitespace().collect();
            Some((f.get(11)?.parse::<f64>().ok()? + f.get(12)?.parse::<f64>().ok()?) / hz)
        });
        self.rss_mb = std::fs::read_to_string("/proc/self/statm").ok().and_then(|s| s.split_whitespace().nth(1)?.parse::<f64>().ok()).map(|p| p * page / 1e6);
        let now = std::time::Instant::now();
        if let (Some(c), Some((t0, c0))) = (cpu_s, self.last) {
            let dt = now.duration_since(t0).as_secs_f64();
            if dt >= 1.0 {
                let core = 100.0 * (c - c0) / dt;
                self.pct_core = Some(core);
                self.pct_all = Some(core / self.cores as f64);
                self.last = Some((now, c));
            }
        } else if let Some(c) = cpu_s {
            self.last = Some((now, c));
        }
        self.trend_sample(t_s);
    }
    #[cfg(not(target_os = "linux"))]
    pub fn sample(&mut self, _t_s: f64) {}

    fn trend_sample(&mut self, t_s: f64) {
        if let Some(r) = self.rss_mb {
            if self.samples.back().is_none_or(|s| t_s - s.0 >= 10.0) {
                self.samples.push_back((t_s, r));
            }
            while self.samples.front().is_some_and(|s| t_s - s.0 > 600.0) {
                self.samples.pop_front();
            }
        }
    }

    /// "flat" or "rising" from the slope of the last 10 minutes, "warming" before 2 minutes of samples.
    pub fn trend(&self) -> &'static str {
        let n = self.samples.len();
        if n < 12 {
            return "warming";
        }
        let (mx, my) = self.samples.iter().fold((0.0, 0.0), |a, s| (a.0 + s.0, a.1 + s.1));
        let (mx, my) = (mx / n as f64, my / n as f64);
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for s in &self.samples {
            sxy += (s.0 - mx) * (s.1 - my);
            sxx += (s.0 - mx) * (s.0 - mx);
        }
        let slope_mb_min = if sxx > 0.0 { sxy / sxx * 60.0 } else { 0.0 };
        if slope_mb_min > 0.2 {
            "rising"
        } else {
            "flat"
        }
    }
}

/// `YYYY-MM-DDTHH:MM:SS.mmmZ` and the compact `YYYYMMDDTHHMMSSZ` for a system time.
pub fn utc(t: std::time::SystemTime) -> (String, String) {
    let d = t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dd = doy - (153 * mp + 2) / 5 + 1;
    let mm = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mm <= 2 { y + 1 } else { y };
    let (hh, mi, ss) = (sod / 3600, sod % 3600 / 60, sod % 60);
    (
        format!("{y:04}-{mm:02}-{dd:02}T{hh:02}:{mi:02}:{ss:02}.{:03}Z", d.subsec_millis()),
        format!("{y:04}{mm:02}{dd:02}T{hh:02}{mi:02}{ss:02}Z"),
    )
}

pub fn now_utc() -> String {
    utc(std::time::SystemTime::now()).0
}

/// Milliseconds on the monotonic clock since the first call: it never steps with the host clock, so it measures
/// how long ago a segment arrived (the UTC time of `unix_ms` is for display and file names).
pub fn mono_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

pub fn unix_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or(Duration::ZERO).as_millis() as u64
}

/// Clip/snapshot id: `c_` / `s_` plus the UTC stamp plus the full counter in hex (four-digit suffixes remain valid).
pub fn new_id(prefix: char, n: u64) -> String {
    let now = std::time::SystemTime::now();
    format!("{prefix}_{}_{n:016x}", utc(now).1)
}

pub fn valid_id(prefix: char, id: &str) -> bool {
    let b = id.as_bytes();
    b.len() >= 23 && b.len() <= 35
        && id.is_ascii()
        && b[0] == prefix as u8
        && b[1] == b'_'
        && b[2..10].iter().all(u8::is_ascii_digit)
        && b[10] == b'T'
        && b[11..17].iter().all(u8::is_ascii_digit)
        && &id[17..19] == "Z_"
        && b[19..].iter().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c))
}

/// FNV-1a over 64 bits, the clip ledger's hash.
#[derive(Clone, Copy, Debug)]
pub struct Fnv(pub u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    pub fn add(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= x as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    pub fn hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(a: &mut Accum, ev: &[(u16, u16, u8, i64)]) {
        for &(x, y, p, t) in ev {
            a.push(x, y, p, t);
        }
    }

    #[test]
    fn nothing_after_t_is_drawn() {
        let mut a = Accum::new(4, 4);
        feed(&mut a, &[(1, 1, 1, 100), (2, 1, 0, 150), (3, 1, 1, 5_000)]);
        a.advance(1_000, None);
        let mut out = vec![0; 16];
        a.polarity(Pol::Both, 1_000, 1_000, 0, &mut out);
        assert_eq!(out[5], 0x80 | 127);
        assert_eq!(out[6], 127);
        assert_eq!(out[7], 0, "an event after T must not show");
        assert_eq!(a.rate_in(0, 1_000).0, 2);
    }

    #[test]
    fn short_windows_have_no_fading_trail_unless_asked() {
        let c = RenderCfg::default();
        assert!(!c.merged(&serde_json::json!({ "window_us": 1000 })).unwrap().afterglow, "FADE_TRAIL_MUST_BE_OFF_AT_SHORT_WINDOWS");
        assert!(c.merged(&serde_json::json!({ "window_us": 20000 })).unwrap().afterglow);
        assert!(c.merged(&serde_json::json!({ "window_us": 1000, "afterglow": true })).unwrap().afterglow);
    }

    #[test]
    fn afterglow_fades_within_one_period() {
        let mut a = Accum::new(2, 1);
        feed(&mut a, &[(0, 0, 1, 0)]);
        a.advance(100_000, None);
        let mut out = vec![0; 2];
        a.polarity(Pol::Both, 500, 1_000, 15_667, &mut out);
        assert_eq!(out[0], 0x80 | 127);
        a.polarity(Pol::Both, 1_000 + 7_833, 1_000, 15_667, &mut out);
        let m = out[0] & 127;
        assert!(m > 40 && m < 70, "half-way through the glow: {m}");
        a.polarity(Pol::Both, 1_000 + 15_667, 1_000, 15_667, &mut out);
        assert_eq!(out[0], 0);
        a.polarity(Pol::Both, 1_100, 1_000, 0, &mut out);
        assert_eq!(out[0], 0, "no glow when it is off");
    }

    #[test]
    fn count_and_time_surface() {
        let mut a = Accum::new(4, 4);
        feed(&mut a, &[(1, 1, 1, 100), (2, 1, 0, 150), (2, 1, 0, 160)]);
        a.advance(2_000, None);
        let mut out = vec![0; 16];
        let n = a.count_plane(Pol::Both, 1_050, 1_000, 2, &mut out);
        assert_eq!((n, out[5], out[6]), (3, 64, 127));
        let mut b = Accum::new(2, 1);
        feed(&mut b, &[(0, 0, 1, 0)]);
        b.advance(10_000, None);
        b.time_surface(Pol::Both, 1_000, 1_000, &mut out[..2]);
        assert_eq!(out[0] & 127, 47);
    }

    #[test]
    fn utc_and_ids() {
        let t = std::time::UNIX_EPOCH + Duration::from_millis(1_792_454_400_123);
        assert_eq!(utc(t).0, "2026-10-20T00:00:00.123Z");
        assert!(valid_id('s', "s_20261020T190000Z_0a1f"));
        assert!(!valid_id('s', "s_20261020T190000Z_0a1g"));
        assert!(!valid_id('c', "s_20261020T190000Z_0a1f"));
        assert!(valid_id('c', &new_id('c', 3)));
    }


    #[test]
    fn tiles_never_pass_thirty_per_second_with_jittered_frames() {
        let mut r = Renderer::new(4, 4);
        let deadline = Mutex::new(None);
        let t0 = std::time::Instant::now();
        let p = std::time::Duration::from_nanos(33_333_334);
        let mut draws = Vec::new();
        // Two 60 Hz inputs per period, one just short of each old deadline.
        for k in 0..300u64 {
            let base = k * 66_666_668;
            for ns in [base, base + 16_666_667, base + 66_666_667, base + 66_666_668] {
                let at = t0 + std::time::Duration::from_nanos(ns);
                if r.tiles_due_at(&deadline, at, p) { draws.push(at); }
            }
        }
        assert!(draws.windows(2).all(|w| w[1].duration_since(w[0]) >= p.mul_f64(0.9)), "tile draws were too close");
        for (i, &at) in draws.iter().enumerate() {
            let count = draws[i..].iter().take_while(|&&t| t.duration_since(at) < Duration::from_secs(1)).count();
            assert!(count <= 30, "{count} draws in a sliding second");
        }
    }

    #[test]
    fn fix5_d17_alternating_renderers_share_tile_spacing() {
        let mut renderers = [Renderer::new(4, 4), Renderer::new(4, 4)];
        let sh = crate::state::Shared::new(crate::test_root(), false);
        let t0 = std::time::Instant::now();
        let period = Duration::from_nanos(33_333_334);
        let mut draws = Vec::new();
        for k in 0..1000u64 {
            let at = t0 + Duration::from_millis(k * 5);
            if renderers[k as usize % 2].tiles_due_at(&sh.tile_deadline, at, period) { draws.push(at); }
        }
        assert!(draws.windows(2).all(|w| w[1].duration_since(w[0]) >= period.mul_f64(0.9)), "two renderers drew too close");
        for (i, &at) in draws.iter().enumerate() {
            assert!(draws[i..].iter().take_while(|&&t| t.duration_since(at) < Duration::from_secs(1)).count() <= 30);
        }
    }

}

#[cfg(test)]
#[path = "polarity_tests.rs"]
mod polarity_tests;
