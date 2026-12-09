//! The Representations group: Motion, Rhythm, Space-time and Voxel slices (the SDK's voxel grid),
//! plus the tile bundle that draws all eight pictures of one tick from one accumulator.

use crate::engine::{num_field, Accum, Orient, Plane, Pol, RenderCfg, Renderer, NEVER};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use unievent_repr::{represent_into, Interp, Normalize, Polarity, Repr, Tensor, TimeWindow, VoxelCfg};
use unievent_stream::EventSlice;

/// The tile settings, shared by every client like `render`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewsCfg {
    pub motion_events: u32,
    pub decay_tau_us: u32,
    pub count_window_us: u32,
    pub rhythm_window_us: u32,
    pub spacetime_depth_us: u32,
    pub voxel_window_us: u32,
    pub split_window_us: u32,
}

impl Default for ViewsCfg {
    fn default() -> Self {
        ViewsCfg { motion_events: 20_000, decay_tau_us: 100_000, count_window_us: 33_000, rhythm_window_us: 2_000_000, spacetime_depth_us: 500_000, voxel_window_us: 40_000, split_window_us: 33_000 }
    }
}

impl ViewsCfg {
    /// Sensor time of history the eight tiles need (a replay rebuild feeds at least this much).
    pub fn lookback_us(&self) -> i64 {
        [2_000_000, 6 * self.decay_tau_us as i64, self.count_window_us as i64, self.rhythm_window_us as i64, self.spacetime_depth_us as i64, self.voxel_window_us as i64, self.split_window_us as i64]
            .into_iter()
            .max()
            .unwrap_or(0)
            .clamp(1_000, 6_000_000)
    }

    pub fn merged(&self, v: &Value) -> Result<ViewsCfg, String> {
        let mut c = *self;
        let set = |d: &mut u32, k: &str, lo: f64, hi: f64| -> Result<(), String> {
            if let Some(n) = num_field(v, k, lo, hi)? {
                *d = n.round() as u32;
            }
            Ok(())
        };
        set(&mut c.motion_events, "motion_events", 2_000.0, 100_000.0)?;
        set(&mut c.decay_tau_us, "decay_tau_us", 5_000.0, 1_000_000.0)?;
        set(&mut c.count_window_us, "count_window_us", 5_000.0, 500_000.0)?;
        set(&mut c.rhythm_window_us, "rhythm_window_us", 500_000.0, 4_000_000.0)?;
        set(&mut c.spacetime_depth_us, "spacetime_depth_us", 50_000.0, 2_000_000.0)?;
        set(&mut c.voxel_window_us, "voxel_window_us", 8_000.0, 400_000.0)?;
        set(&mut c.split_window_us, "split_window_us", 5_000.0, 200_000.0)?;
        Ok(c)
    }
}

/// Per-renderer scratch for Motion and Voxel slices.
pub struct Scratch {
    w: usize,
    v: Vec<f32>,
    p: Vec<u8>,
    lit: Vec<u32>,
    mask: Vec<u8>,
    x: Vec<u16>,
    y: Vec<u16>,
    t: Vec<i64>,
    pol: Vec<u8>,
    tensor: Tensor,
}

impl Scratch {
    pub fn new(w: usize, h: usize) -> Scratch {
        Scratch { w, v: vec![0.0; w * h], p: vec![0; w * h], lit: Vec::new(), mask: vec![0; (w + 2) * (h + 2)], x: Vec::new(), y: Vec::new(), t: Vec::new(), pol: Vec::new(), tensor: Tensor::default() }
    }
}

/// Motion: the newest `n` events at or before T (looking back at most 2 s), newest wins per pixel, fading with rank,
/// lone pixels dimmed. Returns (events used, how far back they reach in us).
pub fn motion(acc: &Accum, s: &mut Scratch, t: i64, n: usize, out: &mut [u8]) -> (u64, i64) {
    out.fill(0);
    let w2 = s.w + 2;
    let end = acc.after(t);
    let lim = t - 2_000_000;
    let (mut r, mut back) = (0usize, 0i64);
    s.lit.clear();
    let mut k = end;
    while k > 0 && r < n {
        k -= 1;
        let slot = acc.at(k);
        let te = acc.ev_t[slot];
        if te <= lim {
            break;
        }
        let ip = acc.ev_ip[slot];
        let i = (ip >> 1) as usize;
        if s.v[i] == 0.0 {
            s.v[i] = 1.0 - r as f32 / n as f32;
            s.p[i] = (ip & 1) as u8;
            s.lit.push(i as u32);
            s.mask[(i / s.w + 1) * w2 + i % s.w + 1] = 1;
        }
        back = t - te;
        r += 1;
    }
    for &q in &s.lit {
        let i = q as usize;
        let c = (i / s.w + 1) * w2 + i % s.w + 1;
        let m = &s.mask;
        let nb = m[c - w2 - 1] + m[c - w2] + m[c - w2 + 1] + m[c - 1] + m[c + 1] + m[c + w2 - 1] + m[c + w2] + m[c + w2 + 1];
        let d = if nb >= 2 { 1.0 } else if nb == 1 { 0.72 } else { 0.42 };
        let mm = (127.0 * (52.0 + 203.0 * s.v[i]) * d / 255.0).round() as u8;
        out[i] = (s.p[i] << 7) | mm.clamp(1, 127);
    }
    for &q in &s.lit {
        let i = q as usize;
        s.v[i] = 0.0;
        s.mask[(i / s.w + 1) * w2 + i % s.w + 1] = 0;
    }
    (r as u64, back)
}

/// Rhythm: per pixel, the interval between ON bursts,
/// averaged; a steady pixel shows its beat frequency (bytes 152..255), a pixel that fired in the last 120 ms a
/// context grey (1..32), the rest 0.
pub struct Rhythm {
    w: usize,
    h: usize,
    pub win_us: i64,
    onset: Vec<i64>,
    last_t: Vec<i64>,
    m1: Vec<f32>,
    m2: Vec<f32>,
    n: Vec<u16>,
    lp: Vec<u8>,
    st: Vec<u8>,
    pub steady: u32,
    pub peak: Option<(f64, u32)>,
}

const RHY_FMAX: f64 = 200.0;

impl Rhythm {
    pub fn new(w: usize, h: usize, win_us: i64) -> Rhythm {
        let n = w * h;
        Rhythm { w, h, win_us, onset: vec![NEVER; n], last_t: vec![NEVER; n], m1: vec![0.0; n], m2: vec![0.0; n], n: vec![0; n], lp: vec![0; n], st: vec![0; n], steady: 0, peak: None }
    }

    pub fn reset(&mut self) {
        self.onset.fill(NEVER);
        self.last_t.fill(NEVER);
        self.m1.fill(0.0);
        self.m2.fill(0.0);
        self.n.fill(0);
        self.lp.fill(0);
    }

    #[inline]
    pub fn feed(&mut self, q: usize, p: u8, t: i64) {
        if p == 1 && (self.lp[q] == 0 || t - self.last_t[q] > 60_000) {
            let o = self.onset[q];
            let nq = self.n[q];
            let m = self.m1[q];
            let mut d: f32 = if o > NEVER { (t - o) as f32 / 1e6 } else { -1.0 };
            let mut take = true;
            if d >= 0.0 && nq >= 3 {
                if d < 0.5 * m {
                    take = false;
                } else if d > 1.5 * m {
                    let kk = (d / m).round();
                    if kk >= 2.0 && (d / kk - m).abs() < 0.25 * m {
                        d /= kk;
                    }
                }
            }
            if take {
                if d >= 0.0 {
                    if (d as f64) < self.win_us as f64 / 2e6 {
                        if nq == 0 {
                            self.m1[q] = d;
                            self.m2[q] = d * d;
                        } else {
                            self.m1[q] = 0.8 * m + 0.2 * d;
                            self.m2[q] = 0.8 * self.m2[q] + 0.2 * d * d;
                        }
                        if nq < u16::MAX {
                            self.n[q] = nq + 1;
                        }
                    } else {
                        self.n[q] = 0;
                    }
                }
                self.onset[q] = t;
            }
        }
        self.lp[q] = p;
        self.last_t[q] = t;
    }

    pub fn fmin(&self) -> f64 {
        2e6 / self.win_us.max(1) as f64
    }

    pub fn paint(&mut self, _acc: &Accum, t: i64, out: &mut [u8]) {
        let (w, h) = (self.w, self.h);
        let fmin = self.fmin();
        let lr = (RHY_FMAX / fmin).ln();
        for i in 0..w * h {
            let mut s = 0u8;
            if self.n[i] >= 4 {
                let m = self.m1[i];
                // a beat faster than the scale's top (200 Hz) is sensor noise on real data, not a rhythm
                if m as f64 >= 1.0 / RHY_FMAX && (self.m2[i] - m * m).max(0.0).sqrt() <= 0.35 * m {
                    let age = t - self.onset[i];
                    if age as f64 <= 2.5e6 * m as f64 + 100_000.0 && age <= self.win_us {
                        s = 1;
                    }
                }
            }
            self.st[i] = s;
        }
        let (mut hist, mut hsum) = ([0f64; 64], [0f64; 64]);
        let mut steady = 0u32;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let st = &self.st;
                if st[i] == 1 && x > 0 && y > 0 && x < w - 1 && y < h - 1 {
                    let nb = st[i - 1] + st[i + 1] + st[i - w] + st[i + w] + st[i - w - 1] + st[i - w + 1] + st[i + w - 1] + st[i + w + 1];
                    if nb >= 2 {
                        let f = 1.0 / self.m1[i] as f64;
                        let u = ((f / fmin).ln() / lr).clamp(0.0, 1.0);
                        out[i] = 128 + 24 + (103.0 * u).round() as u8;
                        let hb = ((u * 63.0) as usize).min(63);
                        hist[hb] += 1.0;
                        hsum[hb] += f;
                        steady += 1;
                        continue;
                    }
                }
                let a = t - self.last_t[i];
                out[i] = if (0..120_000).contains(&a) { 1 + (31.0 * (1.0 - a as f64 / 120_000.0)).floor() as u8 } else if a < 0 { 32 } else { 0 };
            }
        }
        self.steady = steady;
        let (mut bi, mut bv) = (0usize, 0f64);
        for b in 0..64 {
            let v = hist[b] + 0.5 * (if b > 0 { hist[b - 1] } else { 0.0 } + if b < 63 { hist[b + 1] } else { 0.0 });
            if v > bv {
                bv = v;
                bi = b;
            }
        }
        self.peak = if bv >= 8.0 {
            let (mut c, mut sf) = (0.0, 0.0);
            for b in bi.saturating_sub(1)..=(bi + 1).min(63) {
                c += hist[b];
                sf += hsum[b];
            }
            (c > 0.0).then(|| (sf / c, c as u32))
        } else {
            None
        };
    }
}

/// The oriented position of sensor pixel (x, y) in a side-`n` square, as the main view's map (demo page `orientMap`).
pub fn orient_xy(o: Orient, n: f32, x: f32, y: f32) -> (f32, f32) {
    let (c, s) = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][(o.rot & 3) as usize];
    let hw = n / 2.0;
    let (dx, dy) = (x + 0.5 - hw, y + 0.5 - hw);
    (hw + o.fx as f32 * (c * dx - s * dy) - 0.5, hw + o.fy as f32 * (s * dx + c * dy) - 0.5)
}

/// Space-time: the events of the last `depth` as points in (x, y, t), oblique, in a square of side `s`.
/// The guide squares are drawn by the client from the same geometry. Returns (stride, events in the window).
pub fn spacetime(acc: &Accum, t: i64, depth: i64, s: usize, o: Orient, cap: usize, out: &mut [u8]) -> (usize, u64) {
    out.fill(0);
    let sf = s as f32;
    let (side, kk, dd) = (0.52 * sf, 0.70f32, 0.34 * sf);
    let wid = side.max(dd + side * kk);
    let (fx, fy) = ((sf - wid) / 2.0, sf - 0.07 * sf - side);
    let (a, b, _) = acc.span(t - depth, t);
    let tot = b - a;
    let step = tot.div_ceil(cap).max(1);
    let sw = acc.w.max(acc.h) as f32;
    let mut k = a + (tot % step);
    while k < b {
        let slot = acc.at(k);
        let te = acc.ev_t[slot];
        let ip = acc.ev_ip[slot];
        let i = (ip >> 1) as usize;
        let age = ((t - te) as f32 / depth.max(1) as f32).clamp(0.0, 1.0);
        let sd = side * (1.0 - (1.0 - kk) * age);
        let sc = sd / sw;
        let (ox, oy) = orient_xy(o, sw, (i % acc.w) as f32, (i / acc.w) as f32);
        let x = (fx + dd * age + (ox + 0.5) * sc) as usize;
        let y = (fy - dd * age + (oy + 0.5) * sc) as usize;
        if x < s && y < s {
            let fr = 1.0 - age;
            let m = if fr > 0.97 { 127 } else { (127.0 * (64.0 + 191.0 * fr * fr) / 255.0).round() as u8 };
            out[y * s + x] = (((ip & 1) as u8) << 7) | m.max(1);
        }
        k += step;
    }
    (step, tot as u64)
}

/// Voxel slices: `represent_into(Repr::Voxel(4 bilinear bins, signed))` over `(T - W, T]`, sum-pooled to bins of
/// side `res`, stacked top to bottom (oldest first). Returns the plane (pool factor in `pool`) and the events used.
pub fn voxel(acc: &Accum, s: &mut Scratch, t: i64, wnd: i64, res: usize) -> (Plane, u64) {
    let (a, b, _) = acc.span(t - wnd, t);
    s.x.clear();
    s.y.clear();
    s.t.clear();
    s.pol.clear();
    for k in a..b {
        let slot = acc.at(k);
        let ip = acc.ev_ip[slot];
        let i = (ip >> 1) as usize;
        s.x.push((i % acc.w) as u16);
        s.y.push((i / acc.w) as u16);
        s.t.push(acc.ev_t[slot]);
        s.pol.push((ip & 1) as u8);
    }
    let (w, h) = (acc.w, acc.h);
    let f = w.max(h).div_ceil(res.max(1)).max(1);
    let (bw, bh) = (w / f, h / f);
    let mut p = Plane { w: bw as u16, h: (4 * bh) as u16, mode: 7, tile: 5, pool: f as u8, data: vec![0; bw * bh * 4] };
    let ev = EventSlice { x: &s.x, y: &s.y, t: &s.t, p: &s.pol, geometry: unievent_core::Geometry::new(w as u16, h as u16) };
    let cfg = VoxelCfg { bins: 4, interp: Interp::Bilinear, polarity: Polarity::Signed, normalize: Normalize::None, window: TimeWindow::Range { t0: t - wnd + 1, t1: t + 1 } };
    if represent_into(&ev, &Repr::Voxel(cfg), &mut s.tensor).is_err() || s.tensor.data.len() != 4 * w * h {
        return (p, 0);
    }
    let sat = 1.0 + 0.6 * ((f * f) as f32 - 1.0);
    for bin in 0..4 {
        let g = &s.tensor.data[bin * w * h..(bin + 1) * w * h];
        for yy in 0..bh {
            for xx in 0..bw {
                let mut v = 0f32;
                for j in 0..f {
                    let row = (yy * f + j) * w + xx * f;
                    for i in 0..f {
                        v += g[row + i];
                    }
                }
                let av = v.abs();
                if av < 0.06 {
                    continue;
                }
                let m = (127.0 * (64.0 + 191.0 * av / sat) / 255.0).round().min(127.0) as u8;
                p.data[(bin * bh + yy) * bw + xx] = (u8::from(v > 0.0) << 7) | m.max(1);
            }
        }
    }
    (p, (b - a) as u64)
}

/// Max-pool a plane by `f`: per block the strongest byte (by magnitude, or the whole byte for rhythm).
pub fn pool(src: &Plane, f: usize) -> Plane {
    if f <= 1 {
        return src.clone();
    }
    let (w, h) = (src.w as usize, src.h as usize);
    let (pw, ph) = (w / f, h / f);
    let rhythm = src.mode == 5;
    let mut d = vec![0u8; pw * ph];
    for y in 0..ph {
        for x in 0..pw {
            let mut best = 0u8;
            for j in 0..f {
                let row = (y * f + j) * w + x * f;
                for &c in &src.data[row..row + f] {
                    let better = if rhythm { c > best } else { (c & 127) > (best & 127) };
                    if better {
                        best = c;
                    }
                }
            }
            d[y * pw + x] = best;
        }
    }
    Plane { w: pw as u16, h: ph as u16, mode: src.mode, tile: src.tile, pool: (src.pool as usize * f) as u8, data: d }
}

/// The smallest pool factor with `w / f <= 1.15 px`.
pub fn pool_factor(w: usize, px: usize) -> usize {
    let mut f = 1;
    while w as f64 / f as f64 > px.max(16) as f64 * 1.15 && f < 6 {
        f += 1;
    }
    f
}

/// All eight tiles of one tick, and the `views` numbers for their footers.
pub fn tiles(r: &mut Renderer, v: &ViewsCfg, c: &RenderCfg, t: i64, px: usize) -> (Vec<Plane>, Value) {
    let (w, h) = (r.acc.w, r.acc.h);
    let f = pool_factor(w.max(h), px);
    let n = w * h;
    let mk = |tile: u8, mode: u8| Plane { w: w as u16, h: h as u16, mode, tile, pool: 1, data: vec![0; n] };
    let mut out = Vec::with_capacity(8);
    let mut m = mk(0, 4);
    let (_, span) = motion(&r.acc, &mut r.vs, t, v.motion_events as usize, &mut m.data);
    out.push(pool(&m, f));
    let mut ts = mk(1, 1);
    r.acc.time_surface(Pol::Both, t, v.decay_tau_us as i64, &mut ts.data);
    out.push(pool(&ts, f));
    let mut cm = mk(2, 2);
    r.acc.count_log(t, v.count_window_us as i64, &mut r.count_cmax, &mut cm.data);
    out.push(pool(&cm, f));
    // the tile always reads over its own window; it shares the main view's tracker unless that one runs another window
    let rwin = v.rhythm_window_us;
    let own = c.mode == crate::engine::Mode::Rhythm && c.rhythm_window_us != rwin;
    if own {
        r.want_tile_rhythm(rwin as i64, t);
    } else {
        r.rhythm_tile = None;
        r.want_rhythm(true, rwin as i64, t);
    }
    let mut rh = mk(3, 5);
    let (peak, fmin) = {
        let rt = if own { r.rhythm_tile.as_mut() } else { r.rhythm.as_mut() }.expect("rhythm on");
        rt.paint(&r.acc, t, &mut rh.data);
        (rt.peak, rt.fmin())
    };
    out.push(pool(&rh, f));
    let s = px.clamp(64, 320);
    let mut st = Plane { w: s as u16, h: s as u16, mode: 6, tile: 4, pool: 1, data: vec![0; s * s] };
    let (step, st_n) = spacetime(&r.acc, t, v.spacetime_depth_us as i64, s, c.orient, 25_000, &mut st.data);
    out.push(st);
    let vres = ((px.saturating_sub(4)) / 2).max(16);
    let vf = w.max(h).div_ceil((vres as f64 * 1.15) as usize).max(1);
    let (mut vx, vn) = voxel(&r.acc, &mut r.vs, t, v.voxel_window_us as i64, w.max(h) / vf);
    vx.tile = 5;
    out.push(vx);
    let sw = v.split_window_us as i64;
    let mut on = mk(6, 0);
    r.acc.polarity(Pol::On, t, sw, 0, &mut on.data);
    out.push(pool(&on, f));
    let mut off = mk(7, 0);
    r.acc.polarity(Pol::Off, t, sw, 0, &mut off.data);
    out.push(pool(&off, f));
    let (n_split, n_on) = r.acc.rate_in(t - sw, t);
    let info = json!({
        "motion_span_ms": span as f64 / 1000.0, "count_max": r.count_cmax,
        "rhythm": peak.map(|(hz, px)| json!({ "peak_hz": hz, "peak_px": px, "fmin_hz": fmin })), "rhythm_window_us": rwin,
        "spacetime": { "step": step, "events": st_n }, "voxel_events": vn,
        "on_events": n_on, "off_events": n_split - n_on, "pool": f,
    });
    (out, info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rhythm_reads_a_steady_blink() {
        let mut a = Accum::new(8, 8);
        let mut r = Rhythm::new(8, 8, 2_000_000);
        // a 3x3 patch blinking ON then OFF at 20 Hz for 1 s
        for k in 0..20i64 {
            let t0 = k * 50_000;
            for y in 2..5u16 {
                for x in 2..5u16 {
                    a.push(x, y, 1, t0);
                    a.push(x, y, 0, t0 + 10_000);
                }
            }
        }
        a.advance(1_000_000, Some(&mut r));
        let mut out = vec![0; 64];
        r.paint(&a, 1_000_000, &mut out);
        assert!(out[3 * 8 + 3] >= 152, "centre pixel is steady: {}", out[3 * 8 + 3]);
        let (hz, _) = r.peak.expect("a peak");
        assert!((hz - 20.0).abs() < 0.5, "peak {hz} Hz");
    }

    #[test]
    fn the_rhythm_tile_keeps_its_own_window_while_the_main_view_shows_rhythm() {
        let mut r = Renderer::new(8, 8);
        for k in 0..20i64 {
            r.acc.push(3, 3, 1, k * 50_000);
        }
        let c = RenderCfg { mode: crate::engine::Mode::Rhythm, rhythm_window_us: 1_000_000, ..RenderCfg::default() };
        let v = ViewsCfg { rhythm_window_us: 3_000_000, ..ViewsCfg::default() };
        r.advance(1_000_000);
        r.main_plane_step(&c, 1_000_000, 16_667);
        let (_, info) = tiles(&mut r, &v, &c, 1_000_000, 64);
        assert_eq!(info["rhythm_window_us"], 3_000_000);
        assert_eq!(r.rhythm.as_ref().map(|t| t.win_us), Some(1_000_000));
        assert_eq!(r.rhythm_tile.as_ref().map(|t| t.win_us), Some(3_000_000));
        let same = ViewsCfg { rhythm_window_us: 1_000_000, ..v };
        tiles(&mut r, &same, &c, 1_000_000, 64);
        assert!(r.rhythm_tile.is_none(), "one tracker serves both when the windows agree");
    }

    #[test]
    fn motion_keeps_the_newest_n() {
        let mut a = Accum::new(4, 4);
        for i in 0..10u16 {
            a.push(i % 4, i / 4, 1, i as i64 * 10);
        }
        let mut s = Scratch::new(4, 4);
        let mut out = vec![0; 16];
        let (n, _) = motion(&a, &mut s, 1_000, 3, &mut out);
        assert_eq!(n, 3);
        assert_eq!(out.iter().filter(|&&b| b != 0).count(), 3);
        assert_ne!(out[9], 0);
        assert_eq!(out[0], 0);
    }

    #[test]
    fn voxel_matches_the_sdk_bins() {
        let mut a = Accum::new(4, 4);
        a.push(1, 1, 1, 1_000);
        a.push(2, 2, 0, 40_000);
        let mut s = Scratch::new(4, 4);
        let (p, n) = voxel(&a, &mut s, 40_000, 40_000, 4);
        assert_eq!(n, 2);
        assert_eq!((p.w, p.h), (4, 16));
        assert!(p.data[5] & 0x80 != 0 && p.data[5] & 127 > 0, "ON in the oldest bin");
        assert!(p.data[3 * 16 + 10] != 0 && p.data[3 * 16 + 10] & 0x80 == 0, "OFF in the newest bin");
    }

    #[test]
    fn pooling_keeps_the_strongest() {
        let p = Plane { w: 2, h: 2, mode: 0, tile: 0, pool: 1, data: vec![0, 0x80 | 20, 90, 0] };
        let q = pool(&p, 2);
        assert_eq!(q.data, vec![90]);
        assert_eq!(pool_factor(320, 320), 1);
        assert_eq!(pool_factor(320, 198), 2);
    }
}
