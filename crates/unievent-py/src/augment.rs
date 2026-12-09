use crate::events::{soa_chunk, soa_ref, to_events, Events};
use crate::ledger::PyLedger;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use unievent_core::count::{Count, Unit};
use unievent_core::EventCD;
use unievent_evidence::{Cause, LossLedger, Stage};
use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    FlipX(f64),
    FlipY(f64),
    Crop(u16, u16),
    TimeShift(i64),
    PolarityFlip(f64),
    Drop(f64),
    Denoise { dt: u32, support: u8 },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    pub x: Vec<u16>,
    pub y: Vec<u16>,
    pub p: Vec<u8>,
    pub t: Vec<i64>,
    pub w: u16,
    pub h: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Removal {
    pub op: &'static str,
    pub cause: Option<Cause>,
    pub events: u64,
}

pub struct Rng(u64);

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub fn mix(a: u64, b: u64) -> u64 {
    splitmix(a ^ splitmix(b))
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        splitmix(self.0)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }
}

fn retain(b: &mut Batch, keep: &[bool]) -> u64 {
    let before = b.t.len();
    let mut i = 0;
    b.x.retain(|_| {
        i += 1;
        keep[i - 1]
    });
    i = 0;
    b.y.retain(|_| {
        i += 1;
        keep[i - 1]
    });
    i = 0;
    b.p.retain(|_| {
        i += 1;
        keep[i - 1]
    });
    i = 0;
    b.t.retain(|_| {
        i += 1;
        keep[i - 1]
    });
    (before - b.t.len()) as u64
}

fn prob(p: f64, what: &str) -> Result<(), String> {
    if (0.0..=1.0).contains(&p) {
        Ok(())
    } else {
        Err(format!("{what} must be in [0, 1], not {p}"))
    }
}

impl Op {
    pub fn name(&self) -> &'static str {
        match self {
            Op::FlipX(_) => "FlipX",
            Op::FlipY(_) => "FlipY",
            Op::Crop(..) => "Crop",
            Op::TimeShift(_) => "TimeShift",
            Op::PolarityFlip(_) => "PolarityFlip",
            Op::Drop(_) => "Drop",
            Op::Denoise { .. } => "Denoise",
        }
    }

    pub fn cause(&self) -> Option<Cause> {
        match self {
            Op::Crop(..) => Some(Cause::OutOfGeometry),
            Op::Drop(_) | Op::Denoise { .. } => Some(Cause::IntentionalFilter),
            _ => None,
        }
    }

    pub fn check(&self) -> Result<(), String> {
        match *self {
            Op::FlipX(p) | Op::FlipY(p) | Op::PolarityFlip(p) => prob(p, "p"),
            Op::Drop(r) => prob(r, "rate"),
            Op::Crop(w, h) if w == 0 || h == 0 => Err("crop size must be positive".into()),
            Op::TimeShift(m) if m < 0 => Err("max_us must be nonnegative".into()),
            Op::Denoise { dt, .. } if dt == 0 => Err("dt_us must be positive".into()),
            Op::Denoise { support, .. } if !(1..=8).contains(&support) => Err("support must be in 1..=8".into()),
            _ => Ok(()),
        }
    }

    pub fn timed(&self) -> bool {
        matches!(self, Op::TimeShift(_) | Op::Denoise { .. })
    }

    pub fn apply(&self, b: &mut Batch, rng: &mut Rng) -> Result<u64, String> {
        match *self {
            Op::FlipX(p) => {
                if rng.unit() < p {
                    for v in b.x.iter_mut() {
                        *v = b.w.saturating_sub(1).saturating_sub(*v);
                    }
                }
                Ok(0)
            }
            Op::FlipY(p) => {
                if rng.unit() < p {
                    for v in b.y.iter_mut() {
                        *v = b.h.saturating_sub(1).saturating_sub(*v);
                    }
                }
                Ok(0)
            }
            Op::PolarityFlip(p) => {
                if rng.unit() < p {
                    for v in b.p.iter_mut() {
                        *v = (*v == 0) as u8;
                    }
                }
                Ok(0)
            }
            Op::Crop(cw, ch) => {
                if cw > b.w || ch > b.h {
                    return Err(format!("crop {cw}x{ch} is larger than the {}x{} geometry", b.w, b.h));
                }
                let ox = rng.below((b.w - cw) as u64 + 1) as u16;
                let oy = rng.below((b.h - ch) as u64 + 1) as u16;
                let keep: Vec<bool> = b.x.iter().zip(&b.y).map(|(&x, &y)| x >= ox && x - ox < cw && y >= oy && y - oy < ch).collect();
                let n = retain(b, &keep);
                for v in b.x.iter_mut() {
                    *v -= ox;
                }
                for v in b.y.iter_mut() {
                    *v -= oy;
                }
                b.w = cw;
                b.h = ch;
                Ok(n)
            }
            Op::TimeShift(m) => {
                let d = rng.below(2 * m as u64 + 1) as i64 - m;
                for v in b.t.iter_mut() {
                    *v = v.checked_add(d).ok_or("time shift overflows the timestamp range")?;
                }
                Ok(0)
            }
            Op::Drop(r) => {
                let keep: Vec<bool> = (0..b.t.len()).map(|_| rng.unit() >= r).collect();
                Ok(retain(b, &keep))
            }
            Op::Denoise { dt, support } => {
                let roi = Roi { x: 0, y: 0, width: b.w, height: b.h };
                let need = Filter::<u64>::state_len(roi).ok_or("geometry too large for the denoise state")?;
                let mut state = vec![0u64; need];
                let cfg = Config { roi, mask: None, baf: Some(Baf { neighbourhood: Neighbourhood::Block, min_support: support, window: Window::Fixed { dt } }) };
                let mut f = Filter::new(cfg, &mut state).map_err(|e| e.to_string())?;
                let ev: Vec<EventCD> = (0..b.t.len()).map(|i| EventCD { x: b.x[i], y: b.y[i], p: b.p[i] as i16, t: b.t[i] }).collect();
                let mut keep = vec![false; ev.len()];
                f.run(&ev, &mut keep).map_err(|e| e.to_string())?;
                drop(f);
                Ok(retain(b, &keep))
            }
        }
    }
}

pub fn compose(ops: &[Op], seed: u64, b: &mut Batch) -> Result<Vec<Removal>, String> {
    let mut out = Vec::with_capacity(ops.len());
    for (i, op) in ops.iter().enumerate() {
        let mut rng = Rng::new(mix(seed, i as u64));
        let n = op.apply(b, &mut rng)?;
        out.push(Removal { op: op.name(), cause: op.cause(), events: n });
    }
    Ok(out)
}

pub fn record(ledger: &mut LossLedger, removals: &[Removal]) {
    for r in removals {
        if let (Some(c), true) = (r.cause, r.events > 0) {
            ledger.record(Stage::Filter, c, 0, 0, Count::exact(Unit::Events, r.events), None);
        }
    }
}

/// An augmentation made by `FlipX`, `FlipY`, `Crop`, `TimeShift`, `PolarityFlip`, `Drop` or `Denoise`.
/// Call `t(events, seed=0, geometry=None, ledger=None)`; removals are counted in the ledger.
#[pyclass(frozen, module = "event_vision_sdk", name = "Transform")]
#[derive(Clone)]
pub struct PyTransform {
    op: Op,
}

fn made(op: Op) -> PyResult<PyTransform> {
    op.check().map_err(PyValueError::new_err)?;
    Ok(PyTransform { op })
}

/// Mirror x once per call with probability `p`.
#[pyfunction]
#[pyo3(name = "FlipX", signature = (p=0.5))]
pub fn flip_x(p: f64) -> PyResult<PyTransform> {
    made(Op::FlipX(p))
}

/// Mirror y once per call with probability `p`.
#[pyfunction]
#[pyo3(name = "FlipY", signature = (p=0.5))]
pub fn flip_y(p: f64) -> PyResult<PyTransform> {
    made(Op::FlipY(p))
}

/// A randomly placed `(width, height)` window with its corner moved to `(0, 0)`; events outside it are removed and counted.
#[pyfunction]
#[pyo3(name = "Crop")]
pub fn crop(size: (u16, u16)) -> PyResult<PyTransform> {
    made(Op::Crop(size.0, size.1))
}

/// One random shift from `-max_us` to `max_us`, applied to all timestamps.
#[pyfunction]
#[pyo3(name = "TimeShift")]
pub fn time_shift(max_us: i64) -> PyResult<PyTransform> {
    made(Op::TimeShift(max_us))
}

/// Swap the polarity of all events with probability `p`, once per call.
#[pyfunction]
#[pyo3(name = "PolarityFlip", signature = (p=0.5))]
pub fn polarity_flip(p: f64) -> PyResult<PyTransform> {
    made(Op::PolarityFlip(p))
}

/// Drop each event independently with probability `rate`.
#[pyfunction]
#[pyo3(name = "Drop")]
pub fn drop_events(rate: f64) -> PyResult<PyTransform> {
    made(Op::Drop(rate))
}

/// Keep an event when at least `support` neighbouring pixels in its 3x3 block fired within `dt_us`.
#[pyfunction]
#[pyo3(name = "Denoise", signature = (dt_us=10_000, support=1))]
pub fn denoise(dt_us: u32, support: u8) -> PyResult<PyTransform> {
    made(Op::Denoise { dt: dt_us, support })
}

fn run<'py>(py: Python<'py>, ops: &[Op], seed: u64, events: &Bound<'py, PyAny>, geometry: Option<(u16, u16)>, ledger: Option<&Bound<'py, PyLedger>>) -> PyResult<(Bound<'py, PyAny>, Vec<Removal>)> {
    let ev = to_events(py, events, geometry)?;
    let ev = ev.bind(py).get();
    if ops.iter().any(Op::timed) {
        ev.microseconds("a TimeShift or Denoise transform")?;
    }
    let piece = ev.soa()?;
    let r = soa_ref(&piece);
    let mut b = Batch { x: r.x.to_vec(), y: r.y.to_vec(), p: r.p.to_vec(), t: r.t.to_vec(), w: ev.geometry.0, h: ev.geometry.1 };
    let removals = py.detach(|| compose(ops, seed, &mut b)).map_err(PyValueError::new_err)?;
    let mut own = ev.ledger.clone().unwrap_or_else(LossLedger::new);
    record(&mut own, &removals);
    if let Some(l) = ledger {
        l.get().update(|l| record(l, &removals));
    }
    let g = (b.w, b.h);
    let out = Events::from_chunk(soa_chunk(b.x, b.y, b.p, b.t, g), Some(own)).with_upstream(ev.upstream.clone()).in_ns(ev.ns);
    Ok((Bound::new(py, out)?.into_any(), removals))
}

fn report_list<'py>(py: Python<'py>, removals: &[Removal]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for r in removals {
        let d = PyDict::new(py);
        d.set_item("transform", r.op)?;
        d.set_item("removed", r.events)?;
        d.set_item("cause", r.cause.map(|c| format!("{c:?}")))?;
        l.append(d)?;
    }
    Ok(l)
}

#[pymethods]
impl PyTransform {
    #[pyo3(signature = (events, *, seed=0, geometry=None, ledger=None))]
    fn __call__<'py>(&self, py: Python<'py>, events: &Bound<'py, PyAny>, seed: u64, geometry: Option<(u16, u16)>, ledger: Option<&Bound<'py, PyLedger>>) -> PyResult<Bound<'py, PyAny>> {
        Ok(run(py, &[self.op], seed, events, geometry, ledger)?.0)
    }

    /// The transform's name.
    #[getter]
    fn name(&self) -> &'static str {
        self.op.name()
    }

    fn __repr__(&self) -> String {
        match self.op {
            Op::FlipX(p) => format!("FlipX(p={p})"),
            Op::FlipY(p) => format!("FlipY(p={p})"),
            Op::Crop(w, h) => format!("Crop(({w}, {h}))"),
            Op::TimeShift(m) => format!("TimeShift(max_us={m})"),
            Op::PolarityFlip(p) => format!("PolarityFlip(p={p})"),
            Op::Drop(r) => format!("Drop(rate={r})"),
            Op::Denoise { dt, support } => format!("Denoise(dt_us={dt}, support={support})"),
        }
    }
}

/// Transforms applied in order, with a `seed`; each call draws its own random numbers.
#[pyclass(frozen, module = "event_vision_sdk", name = "Compose")]
pub struct PyCompose {
    ops: Vec<Op>,
    seed: u64,
    calls: AtomicU64,
    last: Mutex<Vec<Removal>>,
}

#[pymethods]
impl PyCompose {
    #[new]
    #[pyo3(signature = (transforms, *, seed=0))]
    fn new(transforms: &Bound<'_, PyAny>, seed: u64) -> PyResult<Self> {
        let mut ops = Vec::new();
        for t in transforms.try_iter()? {
            let t = t?;
            let t = t.cast::<PyTransform>().map_err(|_| PyTypeError::new_err("Compose takes event_vision_sdk transforms (FlipX, FlipY, Crop, TimeShift, PolarityFlip, Drop, Denoise)"))?;
            ops.push(t.get().op);
        }
        Ok(Self { ops, seed, calls: AtomicU64::new(0), last: Mutex::new(Vec::new()) })
    }

    #[pyo3(signature = (events, *, seed=None, geometry=None, ledger=None))]
    fn __call__<'py>(&self, py: Python<'py>, events: &Bound<'py, PyAny>, seed: Option<u64>, geometry: Option<(u16, u16)>, ledger: Option<&Bound<'py, PyLedger>>) -> PyResult<Bound<'py, PyAny>> {
        let s = seed.unwrap_or_else(|| mix(self.seed, self.calls.fetch_add(1, Ordering::Relaxed)));
        let (out, removals) = run(py, &self.ops, s, events, geometry, ledger)?;
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = removals;
        Ok(out)
    }

    /// What the last call removed.
    #[getter]
    fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        report_list(py, &self.last.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The transforms, in order.
    #[getter]
    fn transforms(&self) -> Vec<PyTransform> {
        self.ops.iter().map(|&op| PyTransform { op }).collect()
    }

    /// The seed.
    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    fn __len__(&self) -> usize {
        self.ops.len()
    }

    fn __repr__(&self) -> String {
        let parts: Vec<String> = self.ops.iter().map(|&op| PyTransform { op }.__repr__()).collect();
        format!("Compose([{}], seed={})", parts.join(", "), self.seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(n: usize, seed: u64) -> Batch {
        let mut r = Rng::new(seed);
        let mut t = 0i64;
        let mut b = Batch { w: 40, h: 30, ..Batch::default() };
        for _ in 0..n {
            b.x.push(r.below(40) as u16);
            b.y.push(r.below(30) as u16);
            b.p.push(r.below(2) as u8);
            t += r.below(50) as i64;
            b.t.push(t);
        }
        b
    }

    fn all() -> Vec<Op> {
        vec![Op::FlipX(0.5), Op::FlipY(0.5), Op::Crop(32, 24), Op::TimeShift(1_000), Op::PolarityFlip(0.5), Op::Drop(0.2), Op::Denoise { dt: 2_000, support: 1 }]
    }

    #[test]
    fn same_seed_same_output_other_seed_differs() {
        let b0 = batch(5_000, 1);
        let run = |seed| {
            let mut b = b0.clone();
            let r = compose(&all(), seed, &mut b).unwrap();
            (b, r)
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7).0, run(8).0);
    }

    #[test]
    fn removals_account_for_every_lost_event() {
        let mut b = batch(8_000, 2);
        let n0 = b.t.len() as u64;
        let r = compose(&all(), 3, &mut b).unwrap();
        assert_eq!(n0 - b.t.len() as u64, r.iter().map(|r| r.events).sum::<u64>());
        assert!(r.iter().find(|r| r.op == "Drop").unwrap().events > 0);
        assert_eq!((b.w, b.h), (32, 24));
        assert!(b.x.iter().all(|&x| x < 32) && b.y.iter().all(|&y| y < 24));
        let mut l = LossLedger::new();
        record(&mut l, &r);
        let lost: u64 = r.iter().filter(|r| r.cause.is_some()).map(|r| r.events).sum();
        assert!(l.events_lost().lo() > 0 && l.events_lost().lo() <= lost);
    }

    #[test]
    fn flips_mirror_and_polarity_inverts() {
        let b0 = batch(100, 4);
        let mut rng = Rng::new(0);
        let mut b = b0.clone();
        Op::FlipX(1.0).apply(&mut b, &mut rng).unwrap();
        Op::FlipY(1.0).apply(&mut b, &mut rng).unwrap();
        Op::PolarityFlip(1.0).apply(&mut b, &mut rng).unwrap();
        for i in 0..100 {
            assert_eq!((b.x[i], b.y[i], b.p[i]), (39 - b0.x[i], 29 - b0.y[i], 1 - b0.p[i]));
        }
        let mut c = b0.clone();
        Op::FlipX(0.0).apply(&mut c, &mut rng).unwrap();
        assert_eq!(c, b0);
    }

    #[test]
    fn time_shift_moves_all_events_by_one_offset_within_bounds() {
        let b0 = batch(100, 5);
        for seed in 0..50 {
            let mut b = b0.clone();
            Op::TimeShift(300).apply(&mut b, &mut Rng::new(seed)).unwrap();
            let d = b.t[0] - b0.t[0];
            assert!((-300..=300).contains(&d));
            assert!(b.t.iter().zip(&b0.t).all(|(a, c)| a - c == d));
        }
    }

    #[test]
    fn denoise_keeps_supported_events_and_drops_isolated_ones() {
        let mut b = Batch { x: vec![5, 6, 30], y: vec![5, 5, 20], p: vec![1, 1, 1], t: vec![100, 150, 160], w: 40, h: 30 };
        let n = Op::Denoise { dt: 1_000, support: 1 }.apply(&mut b, &mut Rng::new(0)).unwrap();
        assert_eq!(n, 2);
        assert_eq!(b.x, vec![6]);
    }

    #[test]
    fn bad_settings_are_refused() {
        assert!(Op::Drop(1.5).check().is_err());
        assert!(Op::FlipX(-0.1).check().is_err());
        assert!(Op::Crop(0, 3).check().is_err());
        assert!(Op::Denoise { dt: 10, support: 9 }.check().is_err());
        let mut b = batch(10, 6);
        assert!(Op::Crop(41, 3).apply(&mut b, &mut Rng::new(0)).is_err());
    }
}
