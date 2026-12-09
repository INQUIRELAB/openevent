//! The motion trigger: the event rate inside an area, in 20 ms bins over a 100 ms window, against a
//! learned background. Above `background + max(threshold, 8 sigma)` it starts a motion clip from its pre-roll in the
//! replay buffer; it ends the clip after `post` seconds below, keeps the frame at the rate peak as the clip's
//! snapshot, then rests for the cooldown.

use crate::clips::{Clips, Kind};
use crate::engine::Frame;
use crate::noise::Mask;
use crate::state::Shared;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::Arc;

pub const BIN_US: i64 = 20_000;
const WIN_BINS: usize = 5;
/// A motion clip ends after this long even while motion goes on.
const MAX_CLIP_US: i64 = 60_000_000;
/// Bins of sensor time the counts hold ahead of the trigger (8 s); an event further ahead or behind is a new clock.
const KEEP_BINS: usize = 400;

/// The trigger's own count of sensor events in its area, in 20 ms bins of sensor time. The live thread feeds it every
/// decoded event before any picture filter, so no noise choice moves a motion boundary. The saved stuck-pixel mask is
/// always left out, whether those pixels are muted at the sensor or not: muting and Learn noise move none either.
pub struct MotionCounts {
    w: usize,
    h: usize,
    area: Option<Option<[f64; 4]>>,
    skip: Option<Arc<Mask>>,
    inside: Vec<bool>,
    /// The first open bin (sensor time / `BIN_US`); `bins[j]` counts bin `base + j`.
    base: Option<i64>,
    bins: VecDeque<u32>,
}

impl MotionCounts {
    pub fn new(w: usize, h: usize) -> MotionCounts {
        MotionCounts { w, h, area: None, skip: None, inside: vec![false; w * h], base: None, bins: VecDeque::new() }
    }

    /// The saved mask (never the picture's choice): its pixels are not counted.
    pub fn set_skip(&mut self, m: Option<Arc<Mask>>) {
        let same = match (&self.skip, &m) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if !same {
            self.skip = m;
            self.build();
        }
    }

    /// A new area (fractions of the view, None the whole view) starts the counts again.
    pub fn set_area(&mut self, a: Option<[f64; 4]>) {
        if self.area != Some(a) {
            self.area = Some(a);
            self.build();
            self.clear();
        }
    }

    fn build(&mut self) {
        let (w, h) = (self.w, self.h);
        let a = self.area.flatten().unwrap_or([0.0, 0.0, 1.0, 1.0]);
        let (x0, y0, x1, y1) = ((a[0] * w as f64) as usize, (a[1] * h as f64) as usize, (a[2] * w as f64).ceil() as usize, (a[3] * h as f64).ceil() as usize);
        let skip = self.skip.clone();
        self.inside = (0..w * h).map(|i| (x0..x1).contains(&(i % w)) && (y0..y1).contains(&(i / w)) && !skip.as_ref().is_some_and(|m| m.words.get(i / 32).is_some_and(|&b| b >> (i % 32) & 1 == 1))).collect();
    }

    /// A new clock (a camera start, a time-base restart): nothing counted so far belongs to it.
    pub fn clear(&mut self) {
        self.base = None;
        self.bins.clear();
    }

    /// One decoded sensor event.
    #[inline(always)]
    pub fn push(&mut self, x: u16, y: u16, t: i64) {
        if !self.inside.get(y as usize * self.w + x as usize).copied().unwrap_or(false) {
            return;
        }
        let k = t.div_euclid(BIN_US);
        let base = *self.base.get_or_insert(k);
        if k < base {
            if k + KEEP_BINS as i64 >= base {
                return; // late: its bin is closed
            }
            self.clear();
            self.base = Some(k);
        }
        let mut j = (k - self.base.unwrap_or(k)) as usize;
        if j >= KEEP_BINS {
            self.clear();
            self.base = Some(k);
            j = 0;
        }
        if j >= self.bins.len() {
            self.bins.resize(j + 1, 0);
        }
        self.bins[j] += 1;
    }

    /// The count of the bin starting at sensor time `b` (a multiple of `BIN_US`); it and every earlier bin close.
    pub fn take(&mut self, b: i64) -> u32 {
        let k = b.div_euclid(BIN_US);
        let mut n = 0;
        let mut base = self.base.unwrap_or(k);
        while base <= k {
            match self.bins.pop_front() {
                Some(c) => {
                    if base == k {
                        n = c;
                    }
                    base += 1;
                }
                None => base = k + 1,
            }
        }
        self.base = Some(base);
        n
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrigCfg {
    pub enabled: bool,
    /// Rate above the background that fires (thousand events per second).
    pub thr_kev_s: f64,
    /// Area as fractions of the view `[x0, y0, x1, y1]`; None is the whole view.
    pub area: Option<[f64; 4]>,
    pub pre_s: f64,
    pub post_s: f64,
    pub cooldown_s: f64,
    pub learn_s: f64,
}

impl Default for TrigCfg {
    fn default() -> Self {
        TrigCfg { enabled: false, thr_kev_s: 150.0, area: None, pre_s: 3.0, post_s: 5.0, cooldown_s: 8.0, learn_s: 10.0 }
    }
}

impl TrigCfg {
    /// Saved settings through the same checks as `trigger.set`; refused ones give the defaults.
    pub fn from_saved(v: Option<&Value>) -> TrigCfg {
        v.map_or_else(TrigCfg::default, |v| {
            TrigCfg::default().merged(v).unwrap_or_else(|e| {
                eprintln!("saved trigger settings refused ({e}); using the defaults");
                TrigCfg::default()
            })
        })
    }

    pub fn merged(&self, v: &Value) -> Result<TrigCfg, String> {
        let mut c = self.clone();
        if let Some(b) = v.get("enabled").and_then(Value::as_bool) {
            c.enabled = b;
        }
        let num = |k: &str, lo: f64, hi: f64| crate::engine::num_field(v, k, lo, hi);
        if let Some(n) = num("thr_kev_s", 1.0, 20_000.0)? {
            c.thr_kev_s = n;
        }
        if let Some(n) = num("pre_s", 0.0, 10.0)? {
            c.pre_s = n;
        }
        if let Some(n) = num("post_s", 1.0, 30.0)? {
            c.post_s = n;
        }
        if let Some(n) = num("cooldown_s", 0.0, 120.0)? {
            c.cooldown_s = n;
        }
        if let Some(n) = num("learn_s", 2.0, 60.0)? {
            c.learn_s = n;
        }
        match v.get("area") {
            None => {}
            Some(Value::Null) => c.area = None,
            Some(a) => {
                let r: [f64; 4] = serde_json::from_value(a.clone()).map_err(|_| "area must be [x0, y0, x1, y1] as fractions".to_string())?;
                if r.iter().any(|x| !(0.0..=1.0).contains(x)) || r[2] - r[0] < 0.02 || r[3] - r[1] < 0.02 {
                    return Err("area must lie inside the view and be at least 2% wide and tall".into());
                }
                c.area = Some(r);
            }
        }
        Ok(c)
    }
}

pub struct Trigger {
    pub cfg: TrigCfg,
    /// off, learning, armed, recording, cooldown, waiting (no camera).
    state: &'static str,
    bg: f64,
    var: f64,
    learn_n: u64,
    learn_until: i64,
    bins: VecDeque<u32>,
    bin_t: Option<i64>,
    rate: f64,
    t_on: f64,
    clip: Option<String>,
    fire_t: i64,
    last_above: i64,
    cool_until: i64,
    peak: f64,
    peak_frame: Option<Arc<Frame>>,
    /// A new peak came while no live frame was drawn (the player owns the view): the live thread draws one.
    want_frame: bool,
    /// The sensor time a clip should end at, once the peak picture it waits for is drawn.
    end_pending: Option<i64>,
    pub fired: u64,
    last_fire_utc: Option<String>,
    message: Option<String>,
}

impl Trigger {
    pub fn new(cfg: TrigCfg) -> Trigger {
        Trigger {
            cfg,
            state: "waiting",
            bg: 0.0,
            var: 0.0,
            learn_n: 0,
            learn_until: 0,
            bins: VecDeque::new(),
            bin_t: None,
            rate: 0.0,
            t_on: 0.0,
            clip: None,
            fire_t: 0,
            last_above: 0,
            cool_until: 0,
            peak: 0.0,
            peak_frame: None,
            want_frame: false,
            end_pending: None,
            fired: 0,
            last_fire_utc: None,
            message: None,
        }
    }

    /// Whether the last tick reached a peak with no live frame to keep; asking clears it.
    pub fn take_want(&mut self) -> bool {
        std::mem::take(&mut self.want_frame)
    }

    /// The live picture for the peak the last tick reached while the player owned the view; a clip that reached its
    /// end on that same tick ends now, with this picture.
    pub fn give_frame(&mut self, f: Arc<Frame>, sh: &Shared, clips: &Clips) {
        if self.clip.is_some() {
            self.peak_frame = Some(f);
        }
        if let Some(t) = self.end_pending.take() {
            self.end_clip(sh, clips, t);
        }
    }

    /// Learn the background again (a new camera start, a new area, the user's ask).
    pub fn relearn(&mut self) {
        self.bin_t = None;
        self.bins.clear();
        self.learn_n = 0;
        self.bg = 0.0;
        self.var = 0.0;
    }

    pub fn set(&mut self, c: TrigCfg, sh: &Shared, clips: &Clips) {
        let area_changed = c.area != self.cfg.area;
        if !c.enabled {
            self.end_clip(sh, clips, self.last_above);
        }
        self.cfg = c;
        if area_changed {
            self.relearn();
        }
    }

    fn sigma_on(&self) -> f64 {
        self.bg + (self.cfg.thr_kev_s * 1000.0).max(8.0 * self.var.max(0.0).sqrt())
    }

    fn end_clip(&mut self, sh: &Shared, clips: &Clips, t: i64) {
        self.end_pending = None;
        if let Some(id) = self.clip.take() {
            let info = self.info();
            clips.stop(Some(&id), t, self.peak_frame.take(), Some(info));
            sh.event("info", "motion_end", "Motion ended. The clip is being saved.", json!({ "ref": { "clip": id } }));
            self.cool_until = t + (self.cfg.cooldown_s * 1e6) as i64;
            self.state = "cooldown";
        }
    }

    fn info(&self) -> Value {
        json!({ "fired_at_us": self.fire_t, "peak_ev_s": self.peak.round(), "background_ev_s": self.bg.round(), "fire_level_ev_s": self.t_on.round(),
                "threshold_kev_s": self.cfg.thr_kev_s, "area": self.cfg.area, "pre_s": self.cfg.pre_s, "post_s": self.cfg.post_s })
    }

    /// Runs on the live thread after each batch of events: closes every 20 ms bin of sensor time the stream passed,
    /// from `counts` (every sensor event in the area, before any picture filter). `frame` is the newest live frame
    /// drawn (kept when the rate peaks).
    pub fn tick(&mut self, sh: &Shared, clips: &Clips, counts: &mut MotionCounts, newest: i64, frame: Option<&Arc<Frame>>) {
        if newest <= crate::engine::NEVER {
            return;
        }
        counts.set_area(self.cfg.area);
        let bt = match self.bin_t {
            Some(b) if newest - b < 2_000_000 && newest >= b => b,
            _ => {
                // a new stream or a long gap: start the bins and the learning again
                self.bin_t = Some(newest.div_euclid(BIN_US) * BIN_US);
                self.bins.clear();
                self.learn_n = 0;
                self.learn_until = newest + (self.cfg.learn_s * 1e6) as i64;
                if self.clip.is_some() {
                    self.end_clip(sh, clips, newest);
                }
                return;
            }
        };
        let mut b = bt;
        while newest >= b + BIN_US {
            let (lo, hi) = (b, b + BIN_US);
            let n = counts.take(lo);
            self.bins.push_back(n);
            if self.bins.len() > WIN_BINS {
                self.bins.pop_front();
            }
            b = hi;
            self.step(sh, clips, hi, frame);
        }
        self.bin_t = Some(b);
    }

    fn step(&mut self, sh: &Shared, clips: &Clips, t: i64, frame: Option<&Arc<Frame>>) {
        let full = self.bins.len() == WIN_BINS;
        self.rate = self.bins.iter().map(|&n| n as f64).sum::<f64>() * 1e6 / (BIN_US as f64 * self.bins.len().max(1) as f64);
        if !full {
            return;
        }
        let r = self.rate;
        if self.end_pending.is_some() {
            // the clip ends as soon as the live loop draws its peak picture
            return;
        }
        if t < self.learn_until || self.learn_n < 50 {
            // learning: running mean and variance
            self.learn_n += 1;
            let d = r - self.bg;
            self.bg += d / self.learn_n as f64;
            self.var += (d * (r - self.bg) - self.var) / self.learn_n as f64;
            if self.state != "recording" {
                self.t_on = self.sigma_on();
                self.state = if self.cfg.enabled { "learning" } else { "off" };
                return;
            }
            // a recording in progress keeps the level it fired with and its stop rule while the background is learned
        } else {
            self.t_on = self.sigma_on();
        }
        let alpha = BIN_US as f64 / 5e6;
        match (self.state, self.cfg.enabled) {
            ("recording", _) => {
                if r > self.t_on * 0.7 {
                    self.last_above = t;
                }
                if r > self.peak {
                    self.peak = r;
                    self.peak_frame = frame.cloned();
                    self.want_frame = frame.is_none();
                }
                if t - self.last_above > (self.cfg.post_s * 1e6) as i64 || t - self.fire_t > MAX_CLIP_US {
                    if self.want_frame {
                        // a peak on this very tick while the player owns the view: its picture first
                        self.end_pending = Some(t);
                    } else {
                        self.end_clip(sh, clips, t);
                    }
                }
                return;
            }
            (_, false) => self.state = "off",
            ("cooldown", true) if t < self.cool_until => {}
            (_, true) => {
                self.state = "armed";
                if r > self.t_on {
                    let start = t - (self.cfg.pre_s * 1e6) as i64;
                    self.fire_t = t;
                    self.last_above = t;
                    self.peak = r;
                    self.peak_frame = frame.cloned();
                    self.want_frame = frame.is_none();
                    match clips.start(Kind::Motion, start, None, Some(self.info())) {
                        Ok(id) => {
                            self.fired += 1;
                            self.last_fire_utc = Some(crate::engine::now_utc());
                            self.message = None;
                            sh.event("info", "motion_start", "Motion detected: recording a motion clip.", json!({ "ref": { "clip": id } }));
                            self.clip = Some(id);
                            self.state = "recording";
                        }
                        Err(e) => {
                            if self.message.as_deref() != Some(&e) {
                                sh.event("warn", "motion_skipped", &format!("Motion detected but not recorded: {e}"), json!({}));
                            }
                            self.message = Some(e);
                            self.cool_until = t + (self.cfg.cooldown_s * 1e6) as i64;
                            self.state = "cooldown";
                        }
                    }
                    return;
                }
            }
        }
        // the background follows slow changes while nothing fires
        if r <= self.t_on {
            let d = r - self.bg;
            self.bg += alpha * d;
            self.var += alpha * (d * d - self.var);
        }
    }

    pub fn status(&self, newest: i64) -> Value {
        let learn_left = if self.state == "learning" { ((self.learn_until - newest) as f64 / 1e6).max(0.0) } else { 0.0 };
        json!({
            "state": if !self.cfg.enabled && self.state != "recording" { "off" } else { self.state },
            "rate_ev_s": self.rate.round(), "background_ev_s": self.bg.round(), "fire_level_ev_s": self.t_on.round(),
            "learn_left_s": (learn_left * 10.0).round() / 10.0, "clip": self.clip, "fired": self.fired, "last_fire_utc": self.last_fire_utc,
            "message": self.message, "cfg": self.cfg,
        })
    }

    /// The live stream stopped: a motion clip in progress ends at the last data.
    pub fn stream_lost(&mut self, sh: &Shared, clips: &Clips) {
        let t = self.bin_t.unwrap_or(self.last_above);
        self.end_clip(sh, clips, t);
        self.bin_t = None;
        self.state = "waiting";
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(name: &str) -> (std::path::PathBuf, Arc<Shared>, Arc<Clips>) {
        let dir = crate::test_root().join(format!("studio-trigger-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sh = Shared::new(dir.clone(), true);
        let c = Clips::new(sh.clone());
        (dir, sh, c)
    }

    /// A trigger recording clip `c_test` since sensor time 0, fired at 1,000 events/s (its threshold over a quiet
    /// background).
    fn recording() -> Trigger {
        let mut t = Trigger::new(TrigCfg { enabled: true, thr_kev_s: 1.0, ..TrigCfg::default() });
        t.bins = VecDeque::from(vec![100; WIN_BINS]);
        t.bin_t = Some(0);
        (t.state, t.clip, t.t_on, t.learn_n) = ("recording", Some("c_test".into()), 1_000.0, 100);
        t
    }

    fn bins(t: &mut Trigger, sh: &Shared, c: &Clips, from: i64, n: u32, count: usize) -> i64 {
        let mut at = from;
        for _ in 0..count {
            t.bins.push_back(n);
            t.bins.pop_front();
            at += BIN_US;
            t.step(sh, c, at, None);
        }
        at
    }

    #[test]
    fn motion_counts_bin_every_event_in_the_area_and_leave_the_saved_mask_out() {
        let mut m = MotionCounts::new(320, 320);
        m.set_area(Some([0.0, 0.0, 0.5, 0.5]));
        m.set_skip(Some(Arc::new(Mask::new(vec![(5, 5)], "m.npy".into(), Value::Null))));
        for k in 0..10 {
            m.push(10, 10, 1_000 + k); // bin 0, inside
            m.push(200, 10, 1_000 + k); // outside the area
            m.push(5, 5, 1_000 + k); // a saved stuck pixel
        }
        m.push(10, 10, BIN_US + 5); // bin 1
        assert_eq!(m.take(0), 10);
        m.push(10, 10, 100); // late for a closed bin: dropped
        assert_eq!(m.take(BIN_US), 1);
        assert_eq!(m.take(2 * BIN_US), 0);
        // a new clock far behind starts the counts again instead of dropping everything as late
        m.push(10, 10, -1_000_000_000);
        assert_eq!(m.take(-1_000_000_000i64.div_euclid(BIN_US) * BIN_US), 1);
    }

    /// A recording's end comes from the trigger's own counts: motion in the counts keeps it going, and it ends one
    /// post-roll after they fall quiet.
    #[test]
    fn a_motion_recording_ends_on_the_sensor_counts() {
        let (dir, sh, c) = store("counts");
        let mut t = recording();
        t.cfg.post_s = 1.0;
        let f = crate::player::still_frame(&mut crate::engine::Renderer::new(320, 320), &crate::engine::RenderCfg::default(), 0);
        let mut m = MotionCounts::new(320, 320);
        let mut end = None;
        for ms in 0..5_000i64 {
            if ms < 2_000 {
                for k in 0..5 {
                    m.push((k * 31 % 320) as u16, 7, ms * 1_000 + k);
                }
            }
            if ms % 16 == 0 {
                t.tick(&sh, &c, &mut m, ms * 1_000, Some(&f));
                if t.clip.is_none() && end.is_none() {
                    end = Some(ms);
                }
            }
        }
        assert!(end.is_some_and(|e| (3_000..3_250).contains(&e)), "ended at {end:?} ms");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_recording_keeps_its_level_and_stop_rule_while_motion_goes_on() {
        let (dir, sh, c) = store("relearn");
        let mut t = recording();
        // 2 s of motion: the clip goes on with the level it fired with
        let at = bins(&mut t, &sh, &c, 0, 100, 100);
        assert_eq!((t.state, t.clip.as_deref(), t.t_on), ("recording", Some("c_test"), 1_000.0));
        // then stillness past the stop rule: the clip waits for its peak picture (the player owned the view) and ends
        // when the live loop gives it
        let still = (t.cfg.post_s * 1e6) as usize / BIN_US as usize + 10;
        bins(&mut t, &sh, &c, at, 0, still);
        assert!(t.end_pending.is_some() && t.clip.is_some(), "the end waits for the peak picture");
        let f = crate::player::still_frame(&mut crate::engine::Renderer::new(320, 320), &crate::engine::RenderCfg::default(), 0);
        t.give_frame(f, &sh, &c);
        assert!(t.clip.is_none() && t.end_pending.is_none());
        assert_eq!(t.state, "cooldown");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn saved_trigger_settings_pass_the_command_checks() {
        assert_eq!(TrigCfg::from_saved(Some(&json!({ "post_s": -1.0, "pre_s": 2.0 }))).post_s, TrigCfg::default().post_s);
        assert_eq!(TrigCfg::from_saved(Some(&json!({ "area": [0.0, 0.0, 0.01, 0.01] }))).area, None);
        assert_eq!(TrigCfg::from_saved(Some(&json!({ "learn_s": 500.0 }))).learn_s, TrigCfg::default().learn_s);
        let ok = TrigCfg::from_saved(Some(&json!({ "enabled": true, "post_s": 7.0, "area": [0.1, 0.1, 0.5, 0.5] })));
        assert!(ok.enabled && ok.post_s == 7.0 && ok.area == Some([0.1, 0.1, 0.5, 0.5]));
        assert_eq!(TrigCfg::from_saved(None).post_s, TrigCfg::default().post_s);
    }
}
