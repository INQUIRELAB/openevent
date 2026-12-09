use unievent_core::EventCD;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub pos_thres: f64,
    pub neg_thres: f64,
    pub sigma_thres: f64,
    pub cutoff_hz: f64,
    pub leak_rate_hz: f64,
    pub leak_jitter: f64,
    pub rate_cov_decades: f64,
    pub shot_noise_rate_hz: f64,
    pub refractory_us: u64,
    pub v2e_slots: bool,
    pub lin_log_dn: f64,
    pub interpolate: u32,
    pub seed: u64,
    pub threads: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            pos_thres: 0.2,
            neg_thres: 0.2,
            sigma_thres: 0.03,
            cutoff_hz: 300.0,
            leak_rate_hz: 0.01,
            leak_jitter: 0.1,
            rate_cov_decades: 0.1,
            shot_noise_rate_hz: 0.001,
            refractory_us: 500,
            v2e_slots: false,
            lin_log_dn: 20.0,
            interpolate: 1,
            seed: 1,
            threads: 1,
        }
    }
}

impl Params {
    pub fn clean() -> Self {
        Params { sigma_thres: 0.0, cutoff_hz: 0.0, leak_rate_hz: 0.0, leak_jitter: 0.0, rate_cov_decades: 0.0, shot_noise_rate_hz: 0.0, refractory_us: 0, ..Params::default() }
    }

    pub fn check(&self) -> Result<(), String> {
        let finite = [self.pos_thres, self.neg_thres, self.sigma_thres, self.cutoff_hz, self.leak_rate_hz, self.leak_jitter, self.rate_cov_decades, self.shot_noise_rate_hz, self.lin_log_dn];
        if finite.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("every simulator parameter is a finite nonnegative number".into());
        }
        if self.pos_thres < MIN_THRES || self.neg_thres < MIN_THRES {
            return Err(format!("pos_thres and neg_thres are at least {MIN_THRES}"));
        }
        if self.interpolate == 0 || self.threads == 0 {
            return Err("interpolate and threads are at least 1".into());
        }
        if i64::try_from(self.refractory_us).is_err() {
            return Err(format!("refractory_us={}: the refractory period is at most {} us", self.refractory_us, i64::MAX));
        }
        Ok(())
    }
}

pub const MIN_THRES: f64 = 0.01;
pub const SHOT_DARK_RATIO: f64 = 0.25;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub frames: u64,
    pub on: u64,
    pub off: u64,
    pub refractory_dropped: u64,
    pub leak: u64,
    pub shot: u64,
}

pub fn lin_log(dn: f64, knee: f64) -> f64 {
    if knee <= 0.0 {
        return dn.max(1e-9).ln();
    }
    let y = if dn <= knee { dn * knee.ln() / knee } else { dn.ln() };
    (y * 1e8).round() / 1e8
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn draw(seed: u64, pixel: u64, step: u64, k: u64) -> f64 {
    let r = splitmix(seed ^ splitmix(pixel ^ splitmix(step.wrapping_mul(0x1000_0000_01b3) ^ k)));
    ((r >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(seed: u64, pixel: u64, k: u64) -> f64 {
    let (u, v) = (draw(seed, pixel, u64::MAX, k), draw(seed, pixel, u64::MAX, k + 1));
    (-2.0 * u.ln()).sqrt() * (2.0 * core::f64::consts::PI * v).cos()
}

struct Pixels {
    base: Vec<f64>,
    lp: Vec<f64>,
    dn: Vec<f64>,
    on: Vec<f64>,
    off: Vec<f64>,
    leak: Vec<f64>,
    last: Vec<i64>,
}

pub struct Simulator {
    p: Params,
    width: u16,
    height: u16,
    px: Pixels,
    t: Option<i64>,
    step: u64,
    stats: Stats,
}

#[derive(Clone, Copy)]
struct Step {
    ta: f64,
    dt: f64,
    index: u64,
    num: f64,
    of: f64,
}

fn each<T: Send>(bands: &mut [Band<'_>], f: impl Fn(&mut Band<'_>) -> T + Sync) -> Vec<T> {
    if bands.len() == 1 {
        return bands.iter_mut().map(f).collect();
    }
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = bands.iter_mut().map(|b| s.spawn(move || f(b))).collect();
        handles.into_iter().map(|h| h.join().expect("simulator band")).collect()
    })
}

impl Simulator {
    pub fn new(width: u16, height: u16, p: Params) -> Result<Self, String> {
        p.check()?;
        if width == 0 || height == 0 || width > 2048 || height > 2048 {
            return Err(format!("geometry {width}x{height}: each side is 1 to 2048 pixels (EVT 2.1 coordinates)"));
        }
        let n = width as usize * height as usize;
        let thres = |mean: f64, k: u64| -> Vec<f64> {
            (0..n as u64).map(|i| (mean + p.sigma_thres * normal(p.seed, i, k)).max(MIN_THRES)).collect()
        };
        let leak = (0..n as u64).map(|i| p.leak_rate_hz * 10f64.powf(p.rate_cov_decades * normal(p.seed, i, 5))).collect();
        let px = Pixels { base: vec![0.0; n], lp: vec![0.0; n], dn: vec![0.0; n], on: thres(p.pos_thres, 1), off: thres(p.neg_thres, 3), leak, last: vec![i64::MIN; n] };
        Ok(Simulator { p, width, height, px, t: None, step: 0, stats: Stats::default() })
    }

    pub fn geometry(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn params(&self) -> &Params {
        &self.p
    }

    pub fn push(&mut self, t: i64, gray: &[u8], out: &mut Vec<EventCD>) -> Result<(), String> {
        let n = self.width as usize * self.height as usize;
        if gray.len() != n {
            return Err(format!("frame of {} bytes for a {}x{} sensor", gray.len(), self.width, self.height));
        }
        self.stats.frames += 1;
        let Some(t0) = self.t else {
            let knee = self.p.lin_log_dn;
            for (i, &v) in gray.iter().enumerate() {
                let l = lin_log(v as f64, knee);
                (self.px.base[i], self.px.lp[i], self.px.dn[i]) = (l, l, v as f64);
            }
            self.t = Some(t);
            return Ok(());
        };
        if t <= t0 {
            return Err(format!("frame time {t} us does not follow {t0} us"));
        }
        let m = self.p.interpolate as u64;
        let span = (t - t0) as f64 / m as f64;
        let steps: Vec<Step> = (0..m).map(|s| Step { ta: t0 as f64 + span * s as f64, dt: span, index: self.step + s, num: s as f64 + 1.0, of: m as f64 }).collect();
        self.step += m;
        self.t = Some(t);
        let start = out.len();
        let w = self.width as usize;
        let threads = self.p.threads.min(self.height as usize).max(1);
        let rows = (self.height as usize).div_ceil(threads);
        let p = self.p;
        let mut parts: Vec<(Vec<EventCD>, Stats)> = Vec::new();
        {
            let Pixels { base, lp, dn, on, off, leak, last } = &mut self.px;
            let band = rows * w;
            let mut bands: Vec<Band<'_>> = base
                .chunks_mut(band)
                .zip(lp.chunks_mut(band))
                .zip(dn.chunks_mut(band))
                .zip(last.chunks_mut(band))
                .zip(on.chunks(band).zip(off.chunks(band)).zip(leak.chunks(band)))
                .zip(gray.chunks(band))
                .enumerate()
                .map(|(k, (((((base, lp), dn), last), ((on, off), leak)), gray)): BandSlices<'_>| Band { p: &p, first: k * band, w, base, lp, dn, last, on, off, leak, gray })
                .collect();
            if p.v2e_slots {
                for step in &steps {
                    let slots = each(&mut bands, |b| b.slots(step)).into_iter().max().unwrap_or(0);
                    parts.extend(each(&mut bands, |b| b.run_v2e(step, slots)));
                }
            } else {
                parts.extend(each(&mut bands, |b| b.run_esim(&steps)));
            }
        }
        for (ev, st) in parts {
            out.extend_from_slice(&ev);
            self.stats.on += st.on;
            self.stats.off += st.off;
            self.stats.refractory_dropped += st.refractory_dropped;
            self.stats.leak += st.leak;
            self.stats.shot += st.shot;
        }
        out[start..].sort_unstable_by_key(|e| (e.t, e.y, e.x, e.p));
        Ok(())
    }
}

type BandSlices<'a> = (usize, (((((&'a mut [f64], &'a mut [f64]), &'a mut [f64]), &'a mut [i64]), ((&'a [f64], &'a [f64]), &'a [f64])), &'a [u8]));

struct Band<'a> {
    p: &'a Params,
    first: usize,
    w: usize,
    base: &'a mut [f64],
    lp: &'a mut [f64],
    dn: &'a mut [f64],
    last: &'a mut [i64],
    on: &'a [f64],
    off: &'a [f64],
    leak: &'a [f64],
    gray: &'a [u8],
}

#[inline(always)]
fn input_at(p: &Params, (d0, d1, leak, on): (f64, f64, f64, f64), pixel: u64, la: f64, step: &Step, tau: Option<f64>) -> (f64, f64, f64) {
    let dn = d0 + (d1 - d0) * step.num / step.of;
    let target = lin_log(dn, p.lin_log_dn);
    let lb = match tau {
        Some(tau) => {
            let inten = (dn + 20.0) / 275.0;
            let eps = (inten * step.dt * 1e-6 / tau).min(1.0);
            la + eps * (target - la)
        }
        None => target,
    };
    let drift = if p.leak_rate_hz > 0.0 {
        let jitter = 1.0 - p.leak_jitter * normal(p.seed ^ step.index.rotate_left(17), pixel, 11);
        step.dt * 1e-6 * leak * jitter * on
    } else {
        0.0
    };
    (dn, lb, drift)
}

impl Band<'_> {
    fn tau(&self) -> Option<f64> {
        (self.p.cutoff_hz > 0.0).then(|| 1.0 / (2.0 * core::f64::consts::PI * self.p.cutoff_hz))
    }

    fn input(&self, i: usize, pixel: u64, la: f64, step: &Step, tau: Option<f64>) -> (f64, f64, f64) {
        input_at(self.p, (self.dn[i], self.gray[i] as f64, self.leak[i], self.on[i]), pixel, la, step, tau)
    }

    #[inline]
    fn shot(&self, i: usize, pixel: u64, dn: f64, lb: f64, step: &Step, b: &mut f64, ev: &mut Vec<EventCD>, st: &mut Stats) {
        let p = self.p;
        if p.shot_noise_rate_hz <= 0.0 {
            return;
        }
        let (x, y) = (((self.first + i) % self.w) as u16, ((self.first + i) / self.w) as u16);
        let inten = (dn + 20.0) / 275.0;
        let r = 0.5 * p.shot_noise_rate_hz * step.dt * 1e-6 * ((SHOT_DARK_RATIO - 1.0) * inten + 1.0);
        let (p_on, p_off) = (r * p.pos_thres / self.on[i], r * p.neg_thres / self.off[i]);
        let u = draw(p.seed, pixel, step.index, 7);
        let t = (step.ta + step.dt).floor() as i64;
        for (fires, on) in [(u > 1.0 - p_on, true), (u < p_off, false)] {
            if fires {
                ev.push(EventCD { x, y, p: on as i16, t });
                if on { st.on += 1 } else { st.off += 1 }
                st.shot += 1;
                *b = lb;
            }
        }
    }

    fn run_esim(&mut self, steps: &[Step]) -> (Vec<EventCD>, Stats) {
        let (mut ev, mut st) = (Vec::new(), Stats::default());
        let p = self.p;
        let tau = self.tau();
        let released = |t: i64, last: i64| p.refractory_us == 0 || last == i64::MIN || t.saturating_sub(last) >= p.refractory_us as i64;
        for i in 0..self.base.len() {
            let pixel = (self.first + i) as u64;
            let (x, y) = (((self.first + i) % self.w) as u16, ((self.first + i) / self.w) as u16);
            let (mut b, mut l) = (self.base[i], self.lp[i]);
            let mut last = self.last[i];
            let (fixed, on_i, off_i) = ((self.dn[i], self.gray[i] as f64, self.leak[i], self.on[i]), self.on[i], self.off[i]);
            for step in steps {
                let la = l;
                let (dn, lb, drift) = input_at(p, fixed, pixel, la, step, tau);
                l = lb;
                let end = lb + drift;
                let slope = end - la;
                let cross = |c: f64| if slope != 0.0 { ((c - la) / slope).clamp(0.0, 1.0) } else { 0.0 };
                loop {
                    let (c, on) = if end - b >= on_i {
                        (b + on_i, true)
                    } else if b - end >= off_i {
                        (b - off_i, false)
                    } else {
                        break;
                    };
                    let t = (step.ta + cross(c) * step.dt).floor() as i64;
                    if !released(t, last) {
                        st.refractory_dropped += 1;
                        b = c;
                        continue;
                    }
                    if on && lb - b < on_i {
                        st.leak += 1;
                    }
                    b = c;
                    last = t;
                    ev.push(EventCD { x, y, p: on as i16, t });
                    if on { st.on += 1 } else { st.off += 1 }
                }
                b -= drift;
                self.shot(i, pixel, dn, lb, step, &mut b, &mut ev, &mut st);
            }
            (self.base[i], self.lp[i], self.dn[i], self.last[i]) = (b, l, self.gray[i] as f64, last);
        }
        (ev, st)
    }

    fn counts(&self, i: usize, diff: f64) -> (u64, bool) {
        if diff > 0.0 {
            ((diff / self.on[i]).floor() as u64, true)
        } else {
            ((-diff / self.off[i]).floor() as u64, false)
        }
    }

    fn slots(&self, step: &Step) -> u64 {
        let tau = self.tau();
        (0..self.base.len())
            .map(|i| {
                let (_, lb, drift) = self.input(i, (self.first + i) as u64, self.lp[i], step, tau);
                self.counts(i, lb - (self.base[i] - drift)).0
            })
            .max()
            .unwrap_or(0)
    }

    fn run_v2e(&mut self, step: &Step, slots: u64) -> (Vec<EventCD>, Stats) {
        let (mut ev, mut st) = (Vec::new(), Stats::default());
        let p = self.p;
        let tau = self.tau();
        let filter = slots > 0 && p.refractory_us as f64 > step.dt / slots as f64;
        for i in 0..self.base.len() {
            let pixel = (self.first + i) as u64;
            let (x, y) = (((self.first + i) % self.w) as u16, ((self.first + i) / self.w) as u16);
            let b0 = self.base[i];
            let mut last = self.last[i];
            let (dn, lb, drift) = self.input(i, pixel, self.lp[i], step, tau);
            let leaked = b0 - drift;
            let (n, on) = self.counts(i, lb - leaked);
            let mut fired = 0u64;
            for k in 0..n {
                let t = if k + 1 == slots { step.ta + step.dt } else { step.ta + step.dt * (k + 1) as f64 / slots as f64 }.floor() as i64;
                if filter {
                    if t.saturating_sub(last.max(0)) <= p.refractory_us as i64 {
                        st.refractory_dropped += 1;
                        continue;
                    }
                    last = t;
                }
                fired += 1;
                if on && lb - b0 < fired as f64 * self.on[i] {
                    st.leak += 1;
                }
                ev.push(EventCD { x, y, p: on as i16, t });
                if on { st.on += 1 } else { st.off += 1 }
            }
            let mut b = if on { leaked + fired as f64 * self.on[i] } else { leaked - fired as f64 * self.off[i] };
            self.shot(i, pixel, dn, lb, step, &mut b, &mut ev, &mut st);
            self.base[i] = b;
            self.lp[i] = lb;
            self.last[i] = last;
            if step.num == step.of {
                self.dn[i] = self.gray[i] as f64;
            }
        }
        (ev, st)
    }
}
