use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::cell::RefCell;
use std::collections::VecDeque;
use unievent_core::EventCD;

pub const RVT_W: usize = 640;
pub const RVT_HP: usize = 384;
pub const RVT_NB: usize = 10;
pub const RVT_NV: usize = 2 * RVT_NB * RVT_HP * RVT_W;
const RVT_SRC_W: u32 = 1280;
const RVT_SRC_H: u32 = 720;

pub struct Fuse {
    pub width: u32,
    pub height: u32,
    pub grid: usize,
    pub rvt: bool,
    xt: Vec<u16>,
    yt: Vec<u16>,
    pub tiles: Vec<u32>,
    cnt: Vec<u8>,
    touched: Vec<u32>,
    kix: Vec<u32>,
    kt: Vec<i64>,
    tmin: i64,
    tmax: i64,
    pub n: u64,
}

impl Fuse {
    pub fn new(width: u32, height: u32, grid: usize, rvt: bool) -> Result<Self, String> {
        if grid == 0 || grid > 64 || width == 0 || height == 0 || width > 65535 || height > 65535 {
            return Err(format!("tiles need 1 <= grid <= 64 and a positive geometry; got grid {grid} for {width}x{height}"));
        }
        let g = grid as u64;
        let xt = (0..width as u64).map(|x| (x * g / width as u64).min(g - 1) as u16).collect();
        let yt = (0..height as u64).map(|y| (y * g / height as u64).min(g - 1) as u16).collect();
        Ok(Fuse {
            width,
            height,
            grid,
            rvt,
            xt,
            yt,
            tiles: vec![0; grid * grid],
            cnt: if rvt { vec![0; RVT_NV] } else { Vec::new() },
            touched: Vec::new(),
            kix: Vec::new(),
            kt: Vec::new(),
            tmin: i64::MAX,
            tmax: i64::MIN,
            n: 0,
        })
    }

    pub fn same(&self, width: u32, height: u32, grid: usize, rvt: bool) -> bool {
        self.width == width && self.height == height && self.grid == grid && self.rvt == rvt
    }

    #[inline(always)]
    pub fn add(&mut self, x: u16, y: u16, p: i16, t: i64) {
        let g = self.grid;
        let tx = self.xt.get(x as usize).map_or(g - 1, |&v| v as usize);
        let ty = self.yt.get(y as usize).map_or(g - 1, |&v| v as usize);
        self.tiles[ty * g + tx] += 1;
        self.n += 1;
        if self.rvt && (x as u32) < RVT_SRC_W && (y as u32) < RVT_SRC_H {
            if t < self.tmin {
                self.tmin = t;
            }
            if t > self.tmax {
                self.tmax = t;
            }
            if (x & 1) == 1 && (y & 1) == 1 {
                let yx = (y as u32 >> 1) * RVT_W as u32 + (x as u32 >> 1);
                self.kix.push(((p > 0) as u32) << 23 | yx);
                self.kt.push(t);
            }
        }
    }

    pub fn finish(&mut self) -> (Vec<u32>, Option<Vec<u32>>) {
        let tiles = std::mem::replace(&mut self.tiles, vec![0; self.grid * self.grid]);
        self.n = 0;
        if !self.rvt {
            return (tiles, None);
        }
        let span = (self.tmax.wrapping_sub(self.tmin)).max(1);
        let nb = RVT_NB as i64;
        for i in 0..self.kix.len() {
            let tb = (((self.kt[i] - self.tmin) * nb) / span).clamp(0, nb - 1);
            let sp = self.kix[i];
            let (p, yx) = (sp >> 23, sp & 0x7F_FFFF);
            let ix = ((p as i64 * nb + tb) as u32) * (RVT_HP * RVT_W) as u32 + yx;
            let c = &mut self.cnt[ix as usize];
            if *c == 0 {
                self.touched.push(ix);
            }
            if *c < 255 {
                *c += 1;
            }
        }
        let mut vox = Vec::with_capacity(self.touched.len());
        for &ix in &self.touched {
            let c = &mut self.cnt[ix as usize];
            vox.push(ix | ((*c).min(10) as u32) << 24);
            *c = 0;
        }
        self.touched.clear();
        self.kix.clear();
        self.kt.clear();
        self.tmin = i64::MAX;
        self.tmax = i64::MIN;
        (tiles, Some(vox))
    }
}

pub struct Built {
    pub events: Vec<EventCD>,
    pub n: usize,
    pub tiles: Vec<u32>,
    pub vox: Option<Vec<u32>>,
    pub t_start: i64,
    pub t_end: i64,
    pub partial: bool,
}

pub struct Assembler {
    pub window_us: i64,
    pub fuse: Fuse,
    cur: Vec<EventCD>,
    pub keep: bool,
    n_cur: usize,
    t_hi: i64,
    pub t_start: Option<i64>,
    lo: i64,
    pub ready: VecDeque<Built>,
    pub resets: u64,
    pub late: u64,
    pub max_gap_windows: i64,
}

impl Assembler {
    pub fn new(window_us: i64, width: u32, height: u32, grid: usize, rvt: bool) -> Result<Self, String> {
        if window_us <= 0 {
            return Err("window must be positive".into());
        }
        Ok(Assembler {
            window_us,
            fuse: Fuse::new(width, height, grid, rvt)?,
            cur: Vec::new(),
            keep: true,
            n_cur: 0,
            t_hi: i64::MIN,
            t_start: None,
            lo: 0,
            ready: VecDeque::new(),
            resets: 0,
            late: 0,
            max_gap_windows: 200,
        })
    }

    pub fn with_keep(mut self, keep: bool) -> Self {
        self.keep = keep;
        self
    }

    fn anchor(&mut self, t: i64) -> i64 {
        let a = t - t.rem_euclid(self.window_us);
        self.t_start = Some(a);
        self.lo = a;
        a
    }

    fn set_grid(&mut self, ts: i64) {
        self.t_start = Some(ts);
        self.lo = ts;
    }

    fn close(&mut self, partial: bool) {
        let ts = self.t_start.unwrap_or(0);
        let (tiles, vox) = self.fuse.finish();
        let events = std::mem::take(&mut self.cur);
        let n = std::mem::take(&mut self.n_cur);
        self.t_hi = i64::MIN;
        self.ready.push_back(Built { events, n, tiles, vox, t_start: self.lo, t_end: ts + self.window_us, partial: partial || self.lo != ts });
    }

    pub fn reset(&mut self) {
        self.fuse.finish();
        self.cur.clear();
        self.n_cur = 0;
        self.t_hi = i64::MIN;
        self.t_start = None;
        self.lo = 0;
        self.ready.clear();
    }

    #[inline]
    pub fn push(&mut self, e: EventCD) {
        let t = e.t;
        let ts = match self.t_start {
            Some(s) => s,
            None => self.anchor(t),
        };
        if t < self.lo {
            if self.lo - t > self.window_us {
                self.close(false);
                self.anchor(t);
                self.resets += 1;
            } else {
                self.late += 1;
                return;
            }
        } else if t >= ts + self.window_us {
            let k = (t - ts) / self.window_us;
            self.close(false);
            if k > self.max_gap_windows {
                self.anchor(t);
                self.resets += 1;
            } else {
                for i in 1..k {
                    self.set_grid(ts + i * self.window_us);
                    self.close(false);
                }
                self.set_grid(ts + k * self.window_us);
            }
        }
        self.fuse.add(e.x, e.y, e.p, t);
        if self.keep {
            self.cur.push(e);
        }
        self.n_cur += 1;
        if t > self.t_hi {
            self.t_hi = t;
        }
    }

    pub fn flush_timeout(&mut self) -> Built {
        match self.t_start {
            Some(_) if self.n_cur > 0 => {
                let (tiles, vox) = self.fuse.finish();
                let events = std::mem::take(&mut self.cur);
                let n = std::mem::take(&mut self.n_cur);
                let hi = self.t_hi.max(self.lo);
                self.t_hi = i64::MIN;
                let b = Built { events, n, tiles, vox, t_start: self.lo, t_end: hi + 1, partial: true };
                self.lo = hi;
                b
            }
            Some(_) => {
                let (tiles, vox) = self.fuse.finish();
                Built { events: Vec::new(), n: 0, tiles, vox, t_start: self.lo, t_end: self.lo, partial: true }
            }
            None => {
                let (tiles, vox) = self.fuse.finish();
                Built { events: Vec::new(), n: 0, tiles, vox, t_start: 0, t_end: 0, partial: true }
            }
        }
    }

    pub fn finish_all(&mut self, partial: bool) {
        if self.n_cur > 0 {
            self.close(partial);
        }
    }
}

pub fn events_to_u64(mut v: Vec<EventCD>) -> Vec<u64> {
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    std::mem::forget(v);
    unsafe { Vec::from_raw_parts(ptr as *mut u64, len * 2, cap * 2) }
}

pub fn u64_as_events(a: &[u64]) -> &[EventCD] {
    unsafe { std::slice::from_raw_parts(a.as_ptr() as *const EventCD, a.len() / 2) }
}

pub fn built_to_py<'py>(py: Python<'py>, b: Built, grid: usize) -> PyResult<Bound<'py, PyTuple>> {
    let n = b.n;
    let ev = PyArray1::from_vec(py, events_to_u64(b.events));
    let tiles = PyArray1::from_vec(py, b.tiles).reshape([grid, grid])?;
    let vox = match b.vox {
        Some(v) => PyArray1::from_vec(py, v).into_any(),
        None => py.None().into_bound(py),
    };
    PyTuple::new(py, [
        ev.into_any(),
        tiles.into_any(),
        vox,
        b.t_start.into_pyobject(py)?.into_any(),
        b.t_end.into_pyobject(py)?.into_any(),
        n.into_pyobject(py)?.into_any(),
        b.partial.into_pyobject(py)?.to_owned().into_any(),
    ])
}

thread_local! {
    static FUSE: RefCell<Option<Fuse>> = const { RefCell::new(None) };
}

#[pyfunction]
#[pyo3(signature = (events, width, height, grid=8, rvt=false))]
pub fn events_to_tiles_and_rvt<'py>(py: Python<'py>, events: PyReadonlyArray1<'py, u64>, width: u32, height: u32, grid: usize, rvt: bool) -> PyResult<Bound<'py, PyTuple>> {
    if !events.is_c_contiguous() || events.len() % 2 != 0 {
        return Err(PyValueError::new_err("events must be a contiguous EVENT_DTYPE array viewed as uint64"));
    }
    let raw = events.as_slice()?;
    let (tiles, vox) = py.detach(|| {
        FUSE.with(|cell| -> Result<(Vec<u32>, Option<Vec<u32>>), String> {
            let mut slot = cell.borrow_mut();
            if !slot.as_ref().is_some_and(|f| f.same(width, height, grid, rvt)) {
                *slot = Some(Fuse::new(width, height, grid, rvt)?);
            }
            let f = slot.as_mut().unwrap();
            for e in u64_as_events(raw) {
                f.add(e.x, e.y, e.p, e.t);
            }
            Ok(f.finish())
        })
    }).map_err(PyValueError::new_err)?;
    let t = PyArray1::from_vec(py, tiles).reshape([grid, grid])?.into_any();
    let v = match vox {
        Some(v) => PyArray1::from_vec(py, v).into_any(),
        None => py.None().into_bound(py),
    };
    PyTuple::new(py, [t, v])
}

pub const BOX_W: f64 = 640.0;
pub const BOX_H: f64 = 360.0;

pub fn kin(lb: &[f32], nl: usize, pb: &[f32], npv: usize, last_w: i64, prev_w: i64, fw: f64, fh: f64) -> (f64, f64, f64, [u8; 64]) {
    let mut mask = [1u8; 64];
    if nl == 0 {
        return (0.0, 0.0, 0.0, mask);
    }
    let hi: Vec<usize> = (0..nl).filter(|&i| lb[i * 7 + 4] * lb[i * 7 + 5] >= 0.25f32).collect();
    if hi.is_empty() {
        return (0.0, 0.0, 0.0, mask);
    }
    let sx = (8.0f64 / fw) as f32;
    let sy = (8.0f64 / fh) as f32;
    let cl = |v: f32| -> usize { ((v as i32).max(0)).min(7) as usize };
    for &h in &hi {
        let r = &lb[h * 7..h * 7 + 7];
        let (xs0, xs1) = (cl(r[0] * sx), cl(r[2] * sx));
        let (ys0, ys1) = (cl(r[1] * sy), cl(r[3] * sy));
        for y in ys0..=ys1 {
            for x in xs0..=xs1 {
                mask[y * 8 + x] = 0;
            }
        }
    }
    let mut omega = 0.04f64;
    let mut gamma = 0.0f64;
    if npv > 0 && prev_w >= 0 && last_w > prev_w {
        let pv: Vec<usize> = (0..npv).filter(|&i| pb[i * 7 + 4] * pb[i * 7 + 5] >= 0.20f32).collect();
        if !pv.is_empty() {
            let dt = (last_w - prev_w) as f32;
            let (mut any, mut mnv, mut mgv) = (false, 0f32, 0f32);
            for &h in &hi {
                let r = &lb[h * 7..h * 7 + 7];
                let cx = 0.5f32 * (r[0] + r[2]);
                let cy = 0.5f32 * (r[1] + r[3]);
                let cw = 10f32.max(r[2] - r[0]);
                let ch = 10f32.max(r[3] - r[1]);
                let mut bj: isize = -1;
                let mut bd = 0f32;
                for &j in &pv {
                    let q = &pb[j * 7..j * 7 + 7];
                    let px = 0.5f32 * (q[0] + q[2]);
                    let py = 0.5f32 * (q[1] + q[3]);
                    let (dx, dy) = (cx - px, cy - py);
                    let d2 = dx * dx + dy * dy;
                    if bj < 0 || d2 < bd {
                        bd = d2;
                        bj = j as isize;
                    }
                }
                let dist = bd.sqrt();
                let diag = (cw * cw + ch * ch).sqrt();
                if dist < 2.2f32 * diag {
                    let q = &pb[bj as usize * 7..bj as usize * 7 + 7];
                    let pw = 10f32.max(q[2] - q[0]);
                    let nv = (dist / cw.min(ch)) / dt;
                    let gv = (cw - pw).abs() / (cw * dt);
                    if !any || nv > mnv {
                        mnv = nv;
                    }
                    if !any || gv > mgv {
                        mgv = gv;
                    }
                    any = true;
                }
            }
            if any {
                omega = 2.0f64.min(omega.max(mnv as f64));
                gamma = 1.0f64.min(mgv as f64);
            }
        }
    }
    (omega, gamma, hi.len() as f64, mask)
}

pub fn nms(pr: &[f32], n: usize, pcols: usize, conf: f32, thr: f32, max_out: usize) -> Vec<[f32; 7]> {
    let mut idx = Vec::new();
    let mut sc = vec![0f32; n];
    let mut cc = vec![0f32; n];
    let mut cp = vec![0i32; n];
    for i in 0..n {
        let r = &pr[i * pcols..(i + 1) * pcols];
        let (mut best, mut bv) = (0i32, r[5]);
        for c in 1..pcols.saturating_sub(5) {
            if r[5 + c] > bv {
                bv = r[5 + c];
                best = c as i32;
            }
        }
        cc[i] = bv;
        cp[i] = best;
        sc[i] = r[4] * bv;
        if sc[i] >= conf {
            idx.push(i);
        }
    }
    idx.sort_by(|&a, &b| if sc[a] > sc[b] { std::cmp::Ordering::Less } else if sc[b] > sc[a] { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal });
    let m = idx.len();
    let mut bx = vec![0f32; m * 4];
    let mut ar = vec![0f32; m];
    for j in 0..m {
        let r = &pr[idx[j] * pcols..];
        bx[4 * j] = r[0] - 0.5f32 * r[2];
        bx[4 * j + 1] = r[1] - 0.5f32 * r[3];
        bx[4 * j + 2] = r[0] + 0.5f32 * r[2];
        bx[4 * j + 3] = r[1] + 0.5f32 * r[3];
        ar[j] = (bx[4 * j + 2] - bx[4 * j]) * (bx[4 * j + 3] - bx[4 * j + 1]);
    }
    let mut dead = vec![false; m];
    let mut out = Vec::new();
    for j in 0..m {
        if dead[j] {
            continue;
        }
        if out.len() < max_out {
            let r = &pr[idx[j] * pcols..];
            out.push([bx[4 * j], bx[4 * j + 1], bx[4 * j + 2], bx[4 * j + 3], r[4], cc[idx[j]], cp[idx[j]] as f32]);
        }
        for k in j + 1..m {
            if dead[k] || cp[idx[k]] != cp[idx[j]] {
                continue;
            }
            let xx1 = bx[4 * j].max(bx[4 * k]);
            let yy1 = bx[4 * j + 1].max(bx[4 * k + 1]);
            let xx2 = bx[4 * j + 2].min(bx[4 * k + 2]);
            let yy2 = bx[4 * j + 3].min(bx[4 * k + 3]);
            let inter = (xx2 - xx1).max(0f32) * (yy2 - yy1).max(0f32);
            let iou = inter / (ar[j] + ar[k] - inter).max(1e-12f32);
            if iou > thr {
                dead[k] = true;
            }
        }
    }
    out
}

fn boxes_of<'py>(a: &Option<PyReadonlyArray2<'py, f32>>) -> PyResult<(Vec<f32>, usize)> {
    match a {
        None => Ok((Vec::new(), 0)),
        Some(a) => {
            let s = a.shape();
            if s[1] != 7 {
                return Err(PyValueError::new_err("boxes must be (N, 7) float32 [x0, y0, x1, y1, obj, cls_conf, cls]"));
            }
            Ok((a.as_array().iter().copied().collect(), s[0]))
        }
    }
}

fn box_frame(width: f64, height: f64) -> PyResult<(f64, f64)> {
    if !(width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0) {
        return Err(PyValueError::new_err(format!("box frame width and height must be positive, not {width} x {height}")));
    }
    Ok((width, height))
}

#[pyfunction]
#[pyo3(signature = (last_boxes, prev_boxes, last_w, prev_w, width=BOX_W, height=BOX_H))]
pub fn update_kinematics<'py>(py: Python<'py>, last_boxes: Option<PyReadonlyArray2<'py, f32>>, prev_boxes: Option<PyReadonlyArray2<'py, f32>>, last_w: i64, prev_w: i64, width: f64, height: f64) -> PyResult<Bound<'py, PyTuple>> {
    let (fw, fh) = box_frame(width, height)?;
    let (lb, nl) = boxes_of(&last_boxes)?;
    let (pb, npv) = boxes_of(&prev_boxes)?;
    let (o, g, n, m) = kin(&lb, nl, &pb, npv, last_w, prev_w, fw, fh);
    let mask: Vec<bool> = m.iter().map(|&v| v != 0).collect();
    PyTuple::new(py, [
        o.into_pyobject(py)?.into_any(),
        g.into_pyobject(py)?.into_any(),
        (n as i64).into_pyobject(py)?.into_any(),
        PyArray1::from_vec(py, mask).reshape([8, 8])?.into_any(),
    ])
}

#[pyfunction]
#[pyo3(signature = (preds, conf=0.05, nms_thresh=0.45, max_out=4096))]
pub fn yolox_nms<'py>(py: Python<'py>, preds: PyReadonlyArray2<'py, f32>, conf: f32, nms_thresh: f32, max_out: usize) -> PyResult<Bound<'py, PyAny>> {
    let s = preds.shape();
    if s[1] < 6 {
        return Err(PyValueError::new_err("preds must be (N, 5 + classes)"));
    }
    let pr: Vec<f32> = if preds.is_c_contiguous() { preds.as_slice()?.to_vec() } else { preds.as_array().iter().copied().collect() };
    let (n, c) = (s[0], s[1]);
    let out = py.detach(|| nms(&pr, n, c, conf, nms_thresh, max_out));
    let k = out.len();
    let flat: Vec<f32> = out.into_iter().flatten().collect();
    Ok(PyArray1::from_vec(py, flat).reshape([k, 7])?.into_any())
}

#[derive(Clone, Copy, PartialEq)]
enum Policy {
    BitDeficit,
    Uniform,
    FullBatch,
    EventCount,
}

struct Cam {
    last_w: i64,
    prev_w: i64,
    omega: f64,
    gamma: f64,
    nhi: f64,
    mask: [u8; 64],
    ewma_out: Option<f64>,
    infs: u64,
    last: Vec<f32>,
    nlast: usize,
}

#[pyclass(module = "event_vision_sdk._native")]
pub struct ServeScheduler {
    policy: Policy,
    cams: Vec<Cam>,
    rr: usize,
    gew: Option<f64>,
    lam_out: f64,
    deadline_ms: f64,
    last_scores: Vec<f64>,
    frames: Vec<(f64, f64)>,
}

pub fn bd_score(omega: f64, gamma: f64, nhi: f64, mask: &[u8; 64], last_w: i64, cur_w: i64, tiles: &[f32], ewma: f64, tau_extra: f64, lam: f64) -> (f64, f64) {
    let mut e_out = 0f64;
    for i in 0..64 {
        if mask[i] != 0 {
            e_out += tiles[i] as f64;
        }
    }
    if last_w < 0 {
        return (100.0, e_out);
    }
    let tau = (cur_w - last_w) as f64 + tau_extra;
    let rel = (if ewma > 1.0 { e_out / ewma } else { e_out }).clamp(0.2, 3.0);
    if nhi == 0.0 {
        return (lam * rel * tau, e_out);
    }
    let bits = (1.0 + (0.04 + omega + 0.5 * gamma) * tau).log2();
    let boost = 1.0 + 0.15 * (1.0 + nhi.min(16.0)).log2();
    (bits * boost + lam * rel * tau, e_out)
}

#[pymethods]
impl ServeScheduler {
    #[new]
    #[pyo3(signature = (n_cameras, policy="bit-deficit", deadline_ms=50.0, lam_out=0.18, width=BOX_W, height=BOX_H))]
    fn new(n_cameras: usize, policy: &str, deadline_ms: f64, lam_out: f64, width: f64, height: f64) -> PyResult<Self> {
        let frame = box_frame(width, height)?;
        let policy = match policy.replace('_', "-").as_str() {
            "bit-deficit" => Policy::BitDeficit,
            "uniform" => Policy::Uniform,
            "full-batch" => Policy::FullBatch,
            "event-count" => Policy::EventCount,
            p => return Err(PyValueError::new_err(format!("unknown policy {p:?}; use bit-deficit, uniform, full-batch or event-count"))),
        };
        if n_cameras == 0 {
            return Err(PyValueError::new_err("n_cameras must be >= 1"));
        }
        let cams = (0..n_cameras)
            .map(|_| Cam { last_w: -1, prev_w: -1, omega: 0.0, gamma: 0.0, nhi: 0.0, mask: [1; 64], ewma_out: None, infs: 0, last: Vec::new(), nlast: 0 })
            .collect();
        Ok(ServeScheduler { policy, cams, rr: 0, gew: None, lam_out, deadline_ms, last_scores: Vec::new(), frames: vec![frame; n_cameras] })
    }

    #[pyo3(signature = (cam, width, height))]
    fn set_frame(&mut self, cam: usize, width: f64, height: f64) -> PyResult<()> {
        if cam >= self.cams.len() {
            return Err(PyValueError::new_err("camera index out of range"));
        }
        self.frames[cam] = box_frame(width, height)?;
        Ok(())
    }

    fn frame(&self, cam: usize) -> PyResult<(f64, f64)> {
        self.frames.get(cam).copied().ok_or_else(|| PyValueError::new_err("camera index out of range"))
    }

    #[pyo3(signature = (cams, widx, age_ms, period_ms, tiles, t_b_ms, q))]
    fn select<'py>(&mut self, py: Python<'py>, cams: PyReadonlyArray1<'py, i64>, widx: PyReadonlyArray1<'py, i64>, age_ms: PyReadonlyArray1<'py, f64>, period_ms: PyReadonlyArray1<'py, f64>, tiles: PyReadonlyArray2<'py, f32>, t_b_ms: f64, q: usize) -> PyResult<Vec<usize>> {
        let (c, w, a, p) = (cams.as_slice()?, widx.as_slice()?, age_ms.as_slice()?, period_ms.as_slice()?);
        let n = c.len();
        if w.len() != n || a.len() != n || p.len() != n || tiles.shape()[0] != n || tiles.shape()[1] != 64 {
            return Err(PyValueError::new_err("select needs equal-length cams, widx, age_ms, period_ms and (n, 64) tiles"));
        }
        if c.iter().any(|&k| k < 0 || k as usize >= self.cams.len()) {
            return Err(PyValueError::new_err("camera index out of range"));
        }
        let t = tiles.as_array();
        let tv: Vec<f32> = t.iter().copied().collect();
        Ok(py.detach(|| self.select_inner(c, w, a, p, &tv, t_b_ms, q)))
    }

    #[pyo3(signature = (cam, widx, boxes=None))]
    fn commit<'py>(&mut self, py: Python<'py>, cam: usize, widx: i64, boxes: Option<PyReadonlyArray2<'py, f32>>) -> PyResult<()> {
        if cam >= self.cams.len() {
            return Err(PyValueError::new_err("camera index out of range"));
        }
        let (b, nb) = boxes_of(&boxes)?;
        let bd = self.policy == Policy::BitDeficit;
        let (fw, fh) = self.frames[cam];
        py.detach(|| {
            let s = &mut self.cams[cam];
            s.infs += 1;
            s.prev_w = s.last_w;
            s.last_w = widx;
            let prev = std::mem::replace(&mut s.last, b);
            let nprev = std::mem::replace(&mut s.nlast, nb);
            if bd {
                let (o, g, h, m) = kin(&s.last, s.nlast, &prev, nprev, s.last_w, s.prev_w, fw, fh);
                s.omega = o;
                s.gamma = g;
                s.nhi = h;
                s.mask = m;
            }
        });
        Ok(())
    }

    fn reset(&mut self) {
        for s in &mut self.cams {
            *s = Cam { last_w: -1, prev_w: -1, omega: 0.0, gamma: 0.0, nhi: 0.0, mask: [1; 64], ewma_out: None, infs: 0, last: Vec::new(), nlast: 0 };
        }
        self.rr = 0;
        self.gew = None;
    }

    #[getter]
    fn camera_inferences(&self) -> Vec<u64> {
        self.cams.iter().map(|s| s.infs).collect()
    }

    #[getter]
    fn last_served(&self) -> Vec<i64> {
        self.cams.iter().map(|s| s.last_w).collect()
    }

    #[getter]
    fn last_scores(&self) -> Vec<f64> {
        self.last_scores.clone()
    }

    #[getter]
    fn policy(&self) -> &'static str {
        match self.policy {
            Policy::BitDeficit => "bit-deficit",
            Policy::Uniform => "uniform",
            Policy::FullBatch => "full-batch",
            Policy::EventCount => "event-count",
        }
    }

    fn kinematics(&self, cam: usize) -> PyResult<(f64, f64, i64)> {
        let s = self.cams.get(cam).ok_or_else(|| PyValueError::new_err("camera index out of range"))?;
        Ok((s.omega, s.gamma, s.nhi as i64))
    }
}

impl ServeScheduler {
    #[allow(clippy::too_many_arguments)]
    fn select_inner(&mut self, c: &[i64], w: &[i64], a: &[f64], p: &[f64], tiles: &[f32], t_b: f64, q: usize) -> Vec<usize> {
        let n = c.len();
        self.last_scores.clear();
        if n == 0 || q == 0 {
            return Vec::new();
        }
        let q = q.min(n);
        let k_total = self.cams.len();
        let sum = |i: usize| -> f64 { tiles[i * 64..i * 64 + 64].iter().map(|&v| v as f64).sum() };
        let mean = (0..n).map(sum).sum::<f64>() / n as f64;
        let mean = mean.max(1.0);
        self.gew = Some(match self.gew {
            None => mean,
            Some(g) => 0.95 * g + 0.05 * mean,
        });
        let gew = self.gew.unwrap();
        match self.policy {
            Policy::Uniform | Policy::FullBatch => {
                let rr = self.rr;
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by_key(|&i| ((c[i] as usize + k_total - rr % k_total) % k_total, i));
                let chosen: Vec<usize> = order.into_iter().take(q).collect();
                self.rr = (c[*chosen.last().unwrap()] as usize + 1) % k_total;
                chosen
            }
            Policy::EventCount | Policy::BitDeficit => {
                let mut scored: Vec<(f64, i64, i64, usize)> = Vec::with_capacity(n);
                for i in 0..n {
                    let k = c[i] as usize;
                    let late = a[i] + t_b > self.deadline_ms;
                    let sc = if self.policy == Policy::EventCount {
                        let s = &self.cams[k];
                        let age = if s.last_w >= 0 { (w[i] - s.last_w) as f64 } else { 2.0 };
                        sum(i) / gew * age
                    } else {
                        let lam = self.lam_out;
                        let s = &mut self.cams[k];
                        let tl = &tiles[i * 64..i * 64 + 64];
                        let e_init: f64 = (0..64).filter(|&j| s.mask[j] != 0).map(|j| tl[j] as f64).sum();
                        let ew = *s.ewma_out.get_or_insert(e_init.max(1.0));
                        let (mut sc, e_out) = bd_score(s.omega, s.gamma, s.nhi, &s.mask, s.last_w, w[i], tl, ew, t_b / p[i], lam);
                        s.ewma_out = Some(0.92 * ew + 0.08 * e_out.max(1.0));
                        let starve = if p[i] <= 25.0 { 7 } else { 14 };
                        if s.last_w >= 0 && w[i] - s.last_w >= starve {
                            sc *= 2.0;
                        }
                        sc
                    };
                    let sc = if late { sc * 0.05 } else { sc };
                    scored.push((sc, c[i], w[i], i));
                }
                self.last_scores = scored.iter().map(|s| s.0).collect();
                scored.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal).then(y.1.cmp(&x.1)).then(y.2.cmp(&x.2)));
                scored.into_iter().take(q).map(|s| s.3).collect()
            }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (omega, gamma, n_hi, out_mask, last_w, cur_w, tiles, ewma_out, tau_extra, lam_out=0.18))]
#[allow(clippy::too_many_arguments)]
pub fn bit_deficit_score<'py>(omega: f64, gamma: f64, n_hi: i64, out_mask: PyReadonlyArray1<'py, bool>, last_w: i64, cur_w: i64, tiles: PyReadonlyArray1<'py, f32>, ewma_out: f64, tau_extra: f64, lam_out: f64) -> PyResult<(f64, f64)> {
    let m = out_mask.as_slice()?;
    let t = tiles.as_slice()?;
    if m.len() != 64 || t.len() != 64 {
        return Err(PyValueError::new_err("out_mask and tiles must hold 64 values"));
    }
    let mut mask = [0u8; 64];
    for i in 0..64 {
        mask[i] = m[i] as u8;
    }
    Ok(bd_score(omega, gamma, n_hi as f64, &mask, last_w, cur_w, t, ewma_out, tau_extra, lam_out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(events_to_tiles_and_rvt, m)?)?;
    m.add_function(wrap_pyfunction!(update_kinematics, m)?)?;
    m.add_function(wrap_pyfunction!(yolox_nms, m)?)?;
    m.add_function(wrap_pyfunction!(bit_deficit_score, m)?)?;
    m.add_class::<ServeScheduler>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(x: u16, y: u16, p: i16, t: i64) -> EventCD {
        EventCD { x, y, p, t }
    }

    #[test]
    fn tiles_match_integer_division_for_1mpx() {
        let mut f = Fuse::new(1280, 720, 8, false).unwrap();
        for (x, y) in [(0u16, 0u16), (159, 89), (160, 90), (1279, 719), (640, 360)] {
            f.add(x, y, 1, 0);
        }
        let (t, v) = f.finish();
        assert!(v.is_none());
        let mut want = vec![0u32; 64];
        for (x, y) in [(0usize, 0usize), (159, 89), (160, 90), (1279, 719), (640, 360)] {
            want[(y / 90) * 8 + x / 160] += 1;
        }
        assert_eq!(t, want);
    }

    #[test]
    fn rvt_voxels_follow_odd_pixel_ten_bin_convention() {
        let mut f = Fuse::new(1280, 720, 8, true).unwrap();
        f.add(1, 1, 1, 0);
        f.add(1, 1, 1, 0);
        f.add(2, 2, 1, 50);
        f.add(3, 5, 0, 100);
        let (_, v) = f.finish();
        let v = v.unwrap();
        let ix0 = (10 * RVT_HP * RVT_W) as u32;
        let ix1 = (9 * RVT_HP * RVT_W + 2 * RVT_W + 1) as u32;
        assert_eq!(v, vec![ix0 | 2 << 24, ix1 | 1 << 24]);
        let (_, v2) = f.finish();
        assert!(v2.unwrap().is_empty());
    }

    #[test]
    fn assembler_splits_on_window_boundaries_and_fills_gaps() {
        let mut a = Assembler::new(1000, 1280, 720, 8, false).unwrap();
        for t in [10i64, 500, 1009, 1010, 3500] {
            a.push(ev(1, 1, 1, t));
        }
        let w: Vec<(i64, i64, usize)> = a.ready.iter().map(|b| (b.t_start, b.t_end, b.events.len())).collect();
        assert_eq!(w, vec![(0, 1000, 2), (1000, 2000, 2), (2000, 3000, 0)]);
        let b = a.flush_timeout();
        assert_eq!((b.t_start, b.t_end, b.events.len(), b.n, b.partial), (3000, 3501, 1, 1, true));
        assert_eq!(a.t_start, Some(3000));
        for t in [3500i64, 3600, 4100] {
            a.push(ev(2, 2, 0, t));
        }
        assert_eq!(a.late, 0);
        let b = a.ready.pop_back().unwrap();
        assert_eq!((b.t_start, b.t_end, b.events.len(), b.partial), (3500, 4000, 2, true));
    }

    #[test]
    fn late_events_are_counted_and_never_enter_a_later_window() {
        let mut a = Assembler::new(50_000, 1280, 720, 8, false).unwrap();
        for t in [10i64, 60_000, 49_999, 70_000] {
            a.push(ev(1, 1, 1, t));
        }
        a.finish_all(true);
        assert_eq!(a.late, 1);
        let w: Vec<(i64, i64, Vec<i64>)> = a.ready.iter().map(|b| (b.t_start, b.t_end, b.events.iter().map(|e| e.t).collect())).collect();
        assert_eq!(w, vec![(0, 50_000, vec![10]), (50_000, 100_000, vec![60_000, 70_000])]);
        assert!(a.ready.iter().all(|b| b.n == b.events.len() && b.events.iter().all(|e| b.t_start <= e.t && e.t < b.t_end)));
    }

    #[test]
    fn keep_false_counts_without_materializing() {
        let mut a = Assembler::new(1000, 1280, 720, 8, true).unwrap();
        let mut k = Assembler::new(1000, 1280, 720, 8, true).unwrap().with_keep(false);
        for t in [10i64, 11, 500, 999, 1003, 2500] {
            a.push(ev(3, 5, 1, t));
            k.push(ev(3, 5, 1, t));
        }
        assert_eq!(a.ready.len(), k.ready.len());
        for (x, y) in a.ready.iter().zip(k.ready.iter()) {
            assert_eq!((x.n, x.events.len(), x.tiles.clone(), x.vox.clone()), (y.n, x.n, y.tiles.clone(), y.vox.clone()));
            assert!(y.events.is_empty());
        }
    }

    #[test]
    fn nms_suppresses_same_class_overlaps_only() {
        let pr = vec![
            10.0, 10.0, 10.0, 10.0, 0.9, 0.9, 0.1, 0.0,
            10.5, 10.0, 10.0, 10.0, 0.8, 0.9, 0.1, 0.0,
            10.5, 10.0, 10.0, 10.0, 0.8, 0.1, 0.9, 0.0,
            50.0, 50.0, 4.0, 4.0, 0.01, 0.9, 0.0, 0.0,
        ];
        let out = nms(&pr, 4, 8, 0.05, 0.45, 100);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0][6], 0.0);
        assert_eq!(out[1][6], 1.0);
    }

    #[test]
    fn kinematics_defaults_and_motion() {
        let (o, g, n, m) = kin(&[], 0, &[], 0, 0, -1, BOX_W, BOX_H);
        assert_eq!((o, g, n), (0.0, 0.0, 0.0));
        assert!(m.iter().all(|&v| v == 1));
        let last = [100f32, 100.0, 140.0, 140.0, 0.9, 0.9, 0.0];
        let prev = [90f32, 100.0, 130.0, 140.0, 0.9, 0.9, 0.0];
        let (o, g, n, m) = kin(&last, 1, &prev, 1, 5, 4, BOX_W, BOX_H);
        assert_eq!(n, 1.0);
        assert!((o - 0.25).abs() < 1e-6);
        assert_eq!(g, 0.0);
        assert_eq!(m[2 * 8 + 1], 0);
    }

    #[test]
    fn kinematics_score_and_frame() {
        let low = [10f32, 10.0, 40.0, 40.0, 1.0, 0.1, 0.0];
        let (_, _, n, m) = kin(&low, 1, &[], 0, 1, -1, BOX_W, BOX_H);
        assert_eq!(n, 0.0);
        assert!(m.iter().all(|&v| v == 1));
        let gen1 = [280f32, 200.0, 300.0, 236.0, 1.0, 0.9, 0.0];
        let (_, _, n, m) = kin(&gen1, 1, &[], 0, 1, -1, 304.0, 240.0);
        assert_eq!(n, 1.0);
        assert_eq!(m[7 * 8 + 7], 0);
        assert_eq!(m.iter().filter(|&&v| v == 0).count(), 2);
        let (_, _, _, m) = kin(&gen1, 1, &[], 0, 1, -1, BOX_W, BOX_H);
        assert_eq!(m[7 * 8 + 7], 1);
    }

    #[test]
    fn scheduler_overhead_is_microseconds() {
        let mut s = ServeScheduler::new(9, "bit-deficit", 50.0, 0.18, BOX_W, BOX_H).unwrap();
        let c: Vec<i64> = (0..9).collect();
        let w = vec![3i64; 9];
        let a = vec![5.0f64; 9];
        let p = vec![50.0f64; 9];
        let tiles: Vec<f32> = (0..9 * 64).map(|i| (i % 17) as f32).collect();
        let t0 = std::time::Instant::now();
        let mut n = 0;
        for _ in 0..1000 {
            n += s.select_inner(&c, &w, &a, &p, &tiles, 20.0, 3).len();
        }
        assert_eq!(n, 3000);
        assert!(t0.elapsed().as_micros() / 1000 < 1000);
    }
}
