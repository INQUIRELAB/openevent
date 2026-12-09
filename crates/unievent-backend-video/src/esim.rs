use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EsimModel {
    Torch,
    Py,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EsimEvent {
    pub x: u16,
    pub y: u16,
    pub p: i8,
    pub t: f64,
}

const ZERO: EsimEvent = EsimEvent { x: 0, y: 0, p: 0, t: 0.0 };

pub struct Esim {
    model: EsimModel,
    w: usize,
    h: usize,
    ct_pos: f32,
    ct_neg: f32,
    refractory: f64,
    lut: [f32; 256],
    threads: usize,
    ranges: usize,
    refv: Vec<f32>,
    last: Vec<f32>,
    tlast: Vec<f64>,
    t: Option<f64>,
    pairs: u64,
    pool: Option<rayon_core::ThreadPool>,
    bins: Vec<Vec<Vec<EsimEvent>>>,
    outs: Vec<Vec<EsimEvent>>,
    cnts: Vec<Vec<u32>>,
}

fn order(a: &EsimEvent, b: &EsimEvent) -> Ordering {
    a.t.total_cmp(&b.t).then(a.y.cmp(&b.y)).then(a.x.cmp(&b.x)).then(a.p.cmp(&b.p))
}

#[derive(Clone, Copy)]
struct Row<'a> {
    w: usize,
    y0: usize,
    ct_pos: f32,
    ct_neg: f32,
    refractory: f64,
    lut: &'a [f32; 256],
    t0: f64,
    t1: f64,
    alias: bool,
}

struct Sink<'a> {
    lo: f64,
    scale: f64,
    top: usize,
    bins: &'a mut [Vec<EsimEvent>],
}

impl Sink<'_> {
    #[inline(always)]
    fn put(&mut self, e: EsimEvent) {
        let r = (((e.t - self.lo) * self.scale) as usize).min(self.top);
        self.bins[r].push(e);
    }
}

fn torch_rows(c: &Row, frame: &[u8], refv: &mut [f32], last: &mut [f32], tlast: &mut [f64], out: &mut Sink) {
    let (t0, t1) = (c.t0 as i64, c.t1 as i64);
    let span = (t1 - t0) as f32;
    let t0f = t0 as f32;
    let tref = c.refractory as i64;
    for (k, &v) in frame.iter().enumerate() {
        let i1 = c.lut[v as usize];
        let r0 = refv[k];
        let up = i1 >= r0;
        let ct = if up { c.ct_pos } else { c.ct_neg };
        let dd = (i1 - r0).abs();
        if dd >= ct {
            let pol: i32 = if up { 1 } else { -1 };
            let ne = (dd / ct) as i32;
            let i0 = last[k];
            let den = i1 - i0;
            let mut tp = tlast[k] as i64;
            for e in 0..ne {
                let num = ((e + 1) * pol) as f32;
                let r = (num.mul_add(ct, r0) - i0) / den;
                let tf = span.mul_add(r, t0f);
                let tv = if tf.is_nan() { i64::MIN } else { tf as i64 };
                if tv.wrapping_sub(tp) > tref || tp == 0 {
                    tp = tv;
                    if tv > 0 {
                        out.put(EsimEvent { x: (k % c.w) as u16, y: (c.y0 + k / c.w) as u16, p: pol as i8, t: tv as f64 });
                    }
                }
            }
            tlast[k] = tp as f64;
            refv[k] = ((pol as f32) * ct).mul_add(ne as f32, r0);
        }
        last[k] = i1;
    }
}

fn py_rows(c: &Row, frame: &[u8], refv: &mut [f32], last: &mut [f32], tlast: &mut [f64], out: &mut Sink) {
    let dt = c.t1 - c.t0;
    for (k, &v) in frame.iter().enumerate() {
        let itdt = c.lut[v as usize];
        let mut it = last[k];
        if ((it - itdt).abs() as f64) > 1e-6 {
            let pol: f32 = if itdt >= it { 1.0 } else { -1.0 };
            let cc = if pol > 0.0 { c.ct_pos } else { c.ct_neg };
            let mut cur = refv[k];
            loop {
                cur += pol * cc;
                if (pol > 0.0 && cur > it && cur <= itdt) || (pol < 0.0 && cur < it && cur >= itdt) {
                    let edt = ((cur - it) as f64) * dt / ((itdt - it) as f64);
                    let t = c.t0 + edt;
                    let ls = tlast[k];
                    if ls == 0.0 || t - ls >= c.refractory {
                        out.put(EsimEvent { x: (k % c.w) as u16, y: (c.y0 + k / c.w) as u16, p: pol as i8, t });
                        tlast[k] = t;
                    }
                    refv[k] = cur;
                    if c.alias {
                        it = cur;
                    }
                } else {
                    break;
                }
            }
        }
        last[k] = itdt;
    }
}

fn isort(a: &mut [EsimEvent]) {
    if a.len() > 32 {
        a.sort_unstable_by(order);
        return;
    }
    for i in 1..a.len() {
        let v = a[i];
        let mut j = i;
        while j > 0 && order(&v, &a[j - 1]) == Ordering::Less {
            a[j] = a[j - 1];
            j -= 1;
        }
        a[j] = v;
    }
}

fn place(bins: &[Vec<Vec<EsimEvent>>], r: usize, lo: f64, width: f64, out: &mut Vec<EsimEvent>, cnt: &mut Vec<u32>) {
    let m: usize = bins.iter().map(|b| b[r].len()).sum();
    if m == 0 {
        return;
    }
    let start = out.len();
    out.resize(start + m, ZERO);
    let dst = &mut out[start..];
    let k = m / 2 + 1;
    let sc = k as f64 / width;
    let bk = |t: f64| (((t - lo) * sc) as usize).min(k - 1);
    cnt.clear();
    cnt.resize(k + 1, 0);
    for e in bins.iter().flat_map(|b| b[r].iter()) {
        cnt[bk(e.t) + 1] += 1;
    }
    for b in 0..k {
        cnt[b + 1] += cnt[b];
    }
    for e in bins.iter().flat_map(|b| b[r].iter()) {
        let b = bk(e.t);
        dst[cnt[b] as usize] = *e;
        cnt[b] += 1;
    }
    let mut s = 0;
    for &e in &cnt[..k] {
        isort(&mut dst[s..e as usize]);
        s = e as usize;
    }
}

impl Esim {
    #[allow(clippy::too_many_arguments)]
    pub fn new(model: EsimModel, width: u16, height: u16, ct_pos: f32, ct_neg: f32, refractory: f64, lut: [f32; 256], threads: usize) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("geometry {width}x{height}"));
        }
        if !(ct_pos > 0.0 && ct_neg > 0.0) {
            return Err("contrast thresholds must be positive".into());
        }
        let n = width as usize * height as usize;
        let threads = threads.clamp(1, height as usize);
        let pool = if threads > 1 {
            Some(rayon_core::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?)
        } else {
            None
        };
        let ranges = if threads > 1 { 4 * threads } else { 1 };
        Ok(Esim {
            model,
            w: width as usize,
            h: height as usize,
            ct_pos,
            ct_neg,
            refractory,
            lut,
            threads,
            ranges,
            refv: vec![0.0; n],
            last: vec![0.0; n],
            tlast: vec![0.0; n],
            t: None,
            pairs: 0,
            pool,
            bins: vec![vec![Vec::new(); ranges]; threads],
            outs: vec![Vec::new(); threads],
            cnts: vec![Vec::new(); threads],
        })
    }

    pub fn push(&mut self, frame: &[u8], t: f64, out: &mut Vec<EsimEvent>) -> Result<(), String> {
        let n = self.w * self.h;
        if frame.len() != n {
            return Err(format!("frame holds {} bytes, expected {n}", frame.len()));
        }
        let Some(t0) = self.t else {
            for (k, &v) in frame.iter().enumerate() {
                self.last[k] = self.lut[v as usize];
            }
            self.refv.copy_from_slice(&self.last);
            self.t = Some(t);
            return Ok(());
        };
        if !(t > t0) {
            return Err(format!("timestamp {t} does not follow {t0}"));
        }
        let rows = self.h.div_ceil(self.threads);
        let chunk = rows * self.w;
        let c = Row { w: self.w, y0: 0, ct_pos: self.ct_pos, ct_neg: self.ct_neg, refractory: self.refractory, lut: &self.lut, t0, t1: t, alias: self.model == EsimModel::Py && self.pairs == 0 };
        let model = self.model;
        let nr = self.ranges;
        let (lo, width) = (t0, (t - t0) / nr as f64);
        let scale = nr as f64 / (t - t0);
        let gen = move |j: usize, f: &[u8], r: &mut [f32], l: &mut [f32], tl: &mut [f64], bins: &mut Vec<Vec<EsimEvent>>| {
            for b in bins.iter_mut() {
                b.clear();
            }
            let cj = Row { y0: j * rows, ..c };
            let mut sink = Sink { lo, scale, top: nr - 1, bins };
            match model {
                EsimModel::Torch => torch_rows(&cj, f, r, l, tl, &mut sink),
                EsimModel::Py => py_rows(&cj, f, r, l, tl, &mut sink),
            }
        };
        let parts = frame.chunks(chunk).zip(self.refv.chunks_mut(chunk)).zip(self.last.chunks_mut(chunk)).zip(self.tlast.chunks_mut(chunk)).zip(self.bins.iter_mut()).enumerate();
        match &self.pool {
            None => {
                for (j, ((((f, r), l), tl), b)) in parts {
                    gen(j, f, r, l, tl, b);
                }
            }
            Some(pool) => pool.scope(|s| {
                for (j, ((((f, r), l), tl), b)) in parts {
                    s.spawn(move |_| gen(j, f, r, l, tl, b));
                }
            }),
        }
        let per = nr.div_ceil(self.threads);
        let bins = &self.bins;
        let sort = move |k: usize, o: &mut Vec<EsimEvent>, cnt: &mut Vec<u32>| {
            o.clear();
            for r in (k * per)..((k + 1) * per).min(nr) {
                place(bins, r, lo + r as f64 * width, width, o, cnt);
            }
        };
        let jobs = self.outs.iter_mut().zip(self.cnts.iter_mut()).enumerate();
        match &self.pool {
            None => {
                for (k, (o, cnt)) in jobs {
                    sort(k, o, cnt);
                }
            }
            Some(pool) => pool.scope(|s| {
                for (k, (o, cnt)) in jobs {
                    s.spawn(move |_| sort(k, o, cnt));
                }
            }),
        }
        out.reserve(self.outs.iter().map(Vec::len).sum());
        for o in &self.outs {
            out.extend_from_slice(o);
        }
        self.t = Some(t);
        self.pairs += 1;
        Ok(())
    }
}

pub fn lin_log_lut(threshold: f64) -> [f32; 256] {
    let f = (1.0 / threshold) * threshold.ln();
    std::array::from_fn(|v| {
        let x = v as f64;
        let y = if x <= threshold { x * f } else { x.ln() };
        ((y * 1e8).round_ties_even() / 1e8) as f32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames() -> Vec<Vec<u8>> {
        (0..6u32).map(|k| (0..64u32).map(|i| ((i * 37 + k * k * 29) % 256) as u8).collect()).collect()
    }

    fn run(model: EsimModel, th: usize) -> Vec<EsimEvent> {
        let mut s = Esim::new(model, 8, 8, 0.2, 0.2, 0.0, lin_log_lut(20.0), th).unwrap();
        let mut ev = Vec::new();
        for (k, f) in frames().iter().enumerate() {
            let t = if model == EsimModel::Torch { 1_000_000.0 * (k as f64 + 1.0) } else { 0.01 * (k as f64 + 1.0) };
            s.push(f, t, &mut ev).unwrap();
        }
        ev
    }

    #[test]
    fn threads_do_not_change_events() {
        for model in [EsimModel::Torch, EsimModel::Py] {
            let a = run(model, 1);
            assert!(!a.is_empty());
            assert!(a.windows(2).all(|w| order(&w[0], &w[1]) != Ordering::Greater));
            assert_eq!(a, run(model, 3));
            assert_eq!(a, run(model, 8));
        }
    }

    #[test]
    fn single_step_matches_hand_count() {
        let mut lut = [0.0f32; 256];
        lut[10] = 0.0;
        lut[20] = 0.5;
        let mut s = Esim::new(EsimModel::Torch, 1, 1, 0.2, 0.2, 0.0, lut, 1).unwrap();
        let mut ev = Vec::new();
        s.push(&[10], 0.0, &mut ev).unwrap();
        s.push(&[20], 1000.0, &mut ev).unwrap();
        assert_eq!(ev.len(), 2);
        assert_eq!((ev[0].p, ev[0].t as i64), (1, 400));
        assert_eq!((ev[1].p, ev[1].t as i64), (1, 800));
    }

    #[test]
    fn lut_follows_v2e_lin_log() {
        let l = lin_log_lut(20.0);
        assert_eq!(l[0], 0.0);
        assert!((l[255] - (255f64).ln() as f32).abs() < 1e-6);
        assert!(l.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn rejects_wrong_frame_size_and_time() {
        let mut s = Esim::new(EsimModel::Py, 4, 4, 0.2, 0.2, 0.0, lin_log_lut(20.0), 1).unwrap();
        assert!(s.push(&[0; 3], 0.0, &mut Vec::new()).is_err());
        s.push(&[0; 16], 1.0, &mut Vec::new()).unwrap();
        assert!(s.push(&[0; 16], 1.0, &mut Vec::new()).is_err());
    }
}
