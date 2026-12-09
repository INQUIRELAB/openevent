use crate::events::{soa_ref, to_events};
use crate::ledger::PyLedger;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use unievent_repr::ReprReport;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Preset {
    pub bins: usize,
    pub cutoff: u8,
    pub dt: i64,
    pub wrap: bool,
    pub monotonic: bool,
    pub closed: bool,
    pub lateness: Option<i64>,
}

impl Preset {
    pub fn named(name: &str) -> Result<Self, String> {
        let rvt = Preset { bins: 10, cutoff: 10, dt: 50_000, wrap: false, monotonic: false, closed: false, lateness: None };
        match name {
            "rvt" => Ok(rvt),
            "rvt_2024" => Ok(Preset { wrap: true, monotonic: true, closed: true, ..rvt }),
            o => Err(format!("stacked_histogram preset must be 'rvt' or 'rvt_2024', not '{o}'")),
        }
    }
}

pub struct Windows {
    pre: Preset,
    w: usize,
    h: usize,
    ends: Option<Vec<i64>>,
    lateness: i64,
    k: usize,
    shut: usize,
    max: Option<i64>,
    pub late: u64,
    pub report: ReprReport,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Geometry,
    Outside,
    Late,
    Used,
}

impl Windows {
    pub fn new(pre: Preset, (w, h): (usize, usize), ends: Option<Vec<i64>>) -> Result<Self, String> {
        if pre.bins == 0 || pre.bins > 255 {
            return Err("bins must be in 1..=255".into());
        }
        if pre.dt <= 0 {
            return Err("dt_us must be positive".into());
        }
        if 2 * pre.bins * w * h > u32::MAX as usize {
            return Err("one window must hold at most 2^32 cells".into());
        }
        if let Some(e) = &ends {
            if e.windows(2).any(|p| p[1] < p[0]) {
                return Err("ends must be nondecreasing".into());
            }
        }
        let lateness = match pre.lateness {
            Some(l) if l < 0 => return Err("lateness_us must be nonnegative".into()),
            Some(l) => l,
            None if pre.monotonic => 0,
            None => pre.dt,
        };
        Ok(Self { pre, w, h, ends, lateness, k: 0, shut: 0, max: None, late: 0, report: ReprReport::default() })
    }

    pub fn cell(&self) -> usize {
        2 * self.pre.bins * self.w * self.h
    }

    fn end(&self, j: usize) -> i64 {
        match &self.ends {
            Some(ts) => ts[j],
            None => (j as i64 + 1).saturating_mul(self.pre.dt) - self.pre.closed as i64,
        }
    }

    fn start(&self, j: usize) -> i64 {
        self.end(j).saturating_sub(self.pre.dt)
    }

    fn closable(&self) -> usize {
        let Some(m) = self.max else { return 0 };
        let w = m.saturating_sub(self.lateness);
        let closed = self.pre.closed as i64;
        match &self.ends {
            Some(ts) => ts.partition_point(|&e| e.saturating_add(closed) <= w),
            None => w.div_euclid(self.pre.dt).max(0) as usize,
        }
    }

    fn total(&self) -> usize {
        match (&self.ends, self.max) {
            (Some(ts), _) => ts.len(),
            (None, Some(m)) => (m.div_euclid(self.pre.dt) + 1).max(0) as usize,
            (None, None) => 0,
        }
    }

    fn first(&self, t: i64) -> Option<usize> {
        let a = match &self.ends {
            Some(ts) if self.pre.closed => ts.partition_point(|&e| e < t),
            Some(ts) => ts.partition_point(|&e| e <= t),
            None => t.div_euclid(self.pre.dt).max(0) as usize,
        };
        if self.ends.as_ref().is_some_and(|ts| a >= ts.len()) || self.start(a) > t {
            None
        } else {
            Some(a)
        }
    }

    fn admit(&mut self, x: u16, y: u16, t: i64) -> Class {
        let c = if (x as usize) >= self.w || (y as usize) >= self.h {
            self.report.out_of_geometry += 1;
            Class::Geometry
        } else {
            match self.first(t) {
                None => {
                    self.report.outside_window += 1;
                    Class::Outside
                }
                Some(a) if a < self.shut => {
                    self.late += 1;
                    Class::Late
                }
                Some(_) => {
                    self.report.used += 1;
                    Class::Used
                }
            }
        };
        self.max = Some(self.max.map_or(t, |m| m.max(t)));
        c
    }

    pub fn raise(&mut self, m: i64) {
        self.max = Some(self.max.map_or(m, |l| l.max(m)));
        self.shut = self.shut.max(self.closable());
    }

    fn fixed(&self, t: i64) -> i64 {
        match self.max {
            Some(m) if self.pre.monotonic && t < m => m,
            _ => t,
        }
    }

    fn emit(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64], upto: usize, out: &mut Vec<u8>) -> Result<usize, String> {
        self.emit_to(x, y, p, t, upto, Target::Grow(out))
    }

    fn emit_to(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64], upto: usize, target: Target<'_>) -> Result<usize, String> {
        if upto <= self.k {
            return Ok(0);
        }
        let closed = self.pre.closed;
        let (lo, hi): (Vec<i64>, Vec<i64>) = (self.k..upto)
            .map(|j| {
                let (s, e) = (self.start(j), self.end(j));
                (t.partition_point(|&v| v < s) as i64, if closed { t.partition_point(|&v| v <= e) } else { t.partition_point(|&v| v < e) } as i64)
            })
            .unzip();
        let cell = self.cell();
        let shape = (self.pre.bins, self.pre.cutoff, (self.w, self.h), self.pre.wrap);
        match target {
            Target::Grow(out) => {
                let at = out.len();
                out.resize(at + lo.len() * cell, 0);
                stack_windows(x, y, p, t, &lo, &hi, shape, &mut out[at..], true)?;
            }
            Target::Slice(out) => stack_windows(x, y, p, t, &lo, &hi, shape, &mut out[..lo.len() * cell], false)?,
            Target::Cells(cells, offsets) => {
                for (&a, &b) in lo.iter().zip(&hi) {
                    window_cells(x, y, p, t, a as usize, b as usize, self.pre.bins, (self.w, self.h), cells);
                    offsets.push(cells.len() as i64);
                }
            }
        }
        self.k = upto;
        Ok(lo.len())
    }

    fn keep_from(&self, t: &[i64]) -> usize {
        if self.ends.as_ref().is_some_and(|ts| self.k >= ts.len()) {
            return t.len();
        }
        let s = self.start(self.k);
        t.partition_point(|&v| v < s)
    }
}

pub struct Stacked {
    pub win: Windows,
    x: Vec<u16>,
    y: Vec<u16>,
    p: Vec<u8>,
    t: Vec<i64>,
    unsorted: bool,
    pub div: u16,
}

impl Stacked {
    pub fn new(win: Windows) -> Self {
        Self { win, x: Vec::new(), y: Vec::new(), p: Vec::new(), t: Vec::new(), unsorted: false, div: 1 }
    }

    pub fn push(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64], out: &mut Vec<u8>) -> Result<usize, String> {
        self.feed(x, y, p, t)?;
        self.drain(false, usize::MAX, Target::Grow(out))
    }

    pub fn feed(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64]) -> Result<(), String> {
        if x.len() != t.len() || y.len() != t.len() || p.len() != t.len() {
            return Err("x, y, p and t must have equal length".into());
        }
        let f = self.div.max(1);
        for i in 0..t.len() {
            let ti = self.win.fixed(t[i]);
            let (xi, yi) = (x[i] / f, y[i] / f);
            if self.win.admit(xi, yi, ti) == Class::Used {
                self.unsorted |= self.t.last().is_some_and(|&l| ti < l);
                self.x.push(xi);
                self.y.push(yi);
                self.p.push(p[i]);
                self.t.push(ti);
            }
            self.win.shut = self.win.shut.max(self.win.closable());
        }
        Ok(())
    }

    pub fn drain(&mut self, last_block: bool, max: usize, target: Target<'_>) -> Result<usize, String> {
        let ready = if last_block { self.win.total() } else { self.win.shut };
        let upto = ready.min(self.win.k.saturating_add(max));
        let n = self.step(upto, target)?;
        if last_block && self.win.k >= ready {
            self.clear();
        }
        Ok(n)
    }

    pub fn buffered(&self) -> usize {
        self.t.len()
    }

    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<usize, String> {
        self.drain(true, usize::MAX, Target::Grow(out))
    }

    fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.p.clear();
        self.t.clear();
    }

    fn step(&mut self, upto: usize, target: Target<'_>) -> Result<usize, String> {
        if upto <= self.win.k {
            return Ok(0);
        }
        if self.unsorted {
            let mut order: Vec<usize> = (0..self.t.len()).collect();
            order.sort_by_key(|&i| self.t[i]);
            self.x = order.iter().map(|&i| self.x[i]).collect();
            self.y = order.iter().map(|&i| self.y[i]).collect();
            self.p = order.iter().map(|&i| self.p[i]).collect();
            self.t = order.iter().map(|&i| self.t[i]).collect();
            self.unsorted = false;
        }
        let n = self.win.emit_to(&self.x, &self.y, &self.p, &self.t, upto, target)?;
        let cut = self.win.keep_from(&self.t);
        self.x.drain(..cut);
        self.y.drain(..cut);
        self.p.drain(..cut);
        self.t.drain(..cut);
        Ok(n)
    }
}

pub fn stacked_whole(x: &[u16], y: &[u16], p: &[u8], t: &[i64], mut win: Windows, out: &mut Vec<u8>) -> Result<(usize, ReprReport, u64), String> {
    let n = t.len();
    if x.len() != n || y.len() != n || p.len() != n {
        return Err("x, y, p and t must have equal length".into());
    }
    let mut fixed;
    let sx: Vec<u16>;
    let sy: Vec<u16>;
    let sp: Vec<u8>;
    let st: Vec<i64>;
    let (x, y, p, t) = if !win.pre.monotonic && t.windows(2).any(|w| w[1] < w[0]) {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| t[i]);
        sx = order.iter().map(|&i| x[i]).collect();
        sy = order.iter().map(|&i| y[i]).collect();
        sp = order.iter().map(|&i| p[i]).collect();
        st = order.iter().map(|&i| t[i]).collect();
        (&sx[..], &sy[..], &sp[..], &st[..])
    } else {
        (x, y, p, t)
    };
    let t = if win.pre.monotonic {
        fixed = t.to_vec();
        let mut m = i64::MIN;
        for v in fixed.iter_mut() {
            m = m.max(*v);
            *v = m;
        }
        &fixed[..]
    } else {
        t
    };
    for i in 0..n {
        win.admit(x[i], y[i], t[i]);
    }
    let upto = win.total();
    let k = win.emit(x, y, p, t, upto, out)?;
    Ok((k, win.report, win.late))
}

fn config(preset: Option<&str>, params: Option<&Bound<'_, PyDict>>) -> PyResult<(Preset, Option<Vec<i64>>)> {
    let mut pre = Preset::named(preset.unwrap_or("rvt")).map_err(PyValueError::new_err)?;
    let mut ends = None;
    if let Some(d) = params {
        for (k, v) in d.iter() {
            if v.is_none() {
                continue;
            }
            match k.extract::<String>()?.as_str() {
                "bins" => pre.bins = v.extract()?,
                "cutoff" => pre.cutoff = v.extract()?,
                "dt_us" => pre.dt = v.extract()?,
                "lateness_us" => pre.lateness = Some(v.extract()?),
                "ends" => ends = Some(v.extract::<PyReadonlyArray1<i64>>().map(|a| a.as_array().to_vec()).or_else(|_| v.extract::<Vec<i64>>())?),
                o => return Err(PyTypeError::new_err(format!("represent('stacked_histogram') got an unexpected keyword argument '{o}' (it takes: bins, cutoff, dt_us, ends, lateness_us)"))),
            }
        }
    }
    Ok((pre, ends))
}

fn with_late(r: &ReprReport, late: u64) -> ReprReport {
    let mut out = *r;
    out.outside_window += late;
    out
}

fn report_dict<'py>(py: Python<'py>, r: &ReprReport, late: u64) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("used", r.used)?;
    d.set_item("out_of_geometry", r.out_of_geometry)?;
    d.set_item("outside_window", r.outside_window)?;
    d.set_item("late", late)?;
    Ok(d)
}

fn tensor<'py>(py: Python<'py>, out: Vec<u8>, n: usize, bins: usize, (w, h): (usize, usize)) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, out).reshape([n, 2 * bins, h, w])?.into_any())
}

#[allow(clippy::too_many_arguments)]
pub fn represent_stacked<'py>(py: Python<'py>, events: &Bound<'py, PyAny>, kind: &str, geometry: Option<(u16, u16)>, ledger: Option<&Bound<'py, PyLedger>>, report: bool, preset: Option<&str>, params: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
    if kind != "stacked_histogram" {
        return Err(PyValueError::new_err(format!("preset '{}' builds kind 'stacked_histogram', not '{kind}'", preset.unwrap_or("rvt"))));
    }
    let (pre, ends) = config(preset, params)?;
    let ev = to_events(py, events, geometry)?;
    let ev = ev.bind(py).get();
    crate::represent::same_geometry(geometry, ev.geometry)?;
    ev.microseconds("represent('stacked_histogram')")?;
    let g = (ev.geometry.0 as usize, ev.geometry.1 as usize);
    let win = Windows::new(pre, g, ends).map_err(PyValueError::new_err)?;
    let piece = ev.soa()?;
    let mut out = Vec::new();
    let (n, rep, late) = py
        .detach(|| {
            let r = soa_ref(&piece);
            stacked_whole(r.x, r.y, r.p, r.t, win, &mut out)
        })
        .map_err(PyValueError::new_err)?;
    crate::represent::record(ledger, &with_late(&rep, late));
    let arr = tensor(py, out, n, pre.bins, g)?;
    if report {
        Ok(PyTuple::new(py, [arr, report_dict(py, &rep, late)?.into_any()])?.into_any())
    } else {
        Ok(arr)
    }
}

/// Stacked-histogram windows over consecutive blocks of events (`rvt` and `rvt_2024` presets).
#[pyclass(module = "event_vision_sdk", name = "StackedHistogram")]
pub struct PyStacked {
    s: Stacked,
    g: (usize, usize),
    ledger: Option<Py<PyLedger>>,
    closed: bool,
}

#[pymethods]
impl PyStacked {
    #[new]
    #[pyo3(signature = (preset="rvt", *, geometry, ledger=None, **params))]
    fn new(preset: &str, geometry: (u16, u16), ledger: Option<Py<PyLedger>>, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let (pre, ends) = config(Some(preset), params)?;
        let g = (geometry.0 as usize, geometry.1 as usize);
        let win = Windows::new(pre, g, ends).map_err(PyValueError::new_err)?;
        Ok(Self { s: Stacked::new(win), g, ledger, closed: false })
    }

    /// Add a block of events and return the windows it completes.
    fn push<'py>(&mut self, py: Python<'py>, events: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if self.closed {
            return Err(PyValueError::new_err("StackedHistogram is finished"));
        }
        let geometry = (self.g.0 as u16, self.g.1 as u16);
        let ev = to_events(py, events, Some(geometry))?;
        let ev = ev.bind(py).get();
        crate::represent::same_geometry(Some(geometry), ev.geometry)?;
        ev.microseconds("StackedHistogram")?;
        let piece = ev.soa()?;
        let mut out = Vec::new();
        let s = &mut self.s;
        let n = py
            .detach(|| {
                let r = soa_ref(&piece);
                s.push(r.x, r.y, r.p, r.t, &mut out)
            })
            .map_err(PyValueError::new_err)?;
        tensor(py, out, n, self.s.win.pre.bins, self.g)
    }

    /// Return the remaining windows; the histogram accepts no more events afterwards.
    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.closed {
            return Err(PyValueError::new_err("StackedHistogram is finished"));
        }
        let mut out = Vec::new();
        let n = self.s.finish(&mut out).map_err(PyValueError::new_err)?;
        self.closed = true;
        if let Some(l) = &self.ledger {
            crate::represent::record(Some(l.bind(py)), &with_late(&self.s.win.report, self.s.win.late));
        }
        tensor(py, out, n, self.s.win.pre.bins, self.g)
    }

    /// Counts of events `used`, `out_of_geometry` and `outside_window` so far.
    #[getter]
    fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        report_dict(py, &self.s.win.report, self.s.win.late)
    }

    /// The number of windows emitted so far.
    #[getter]
    fn windows(&self) -> usize {
        self.s.win.k
    }
}

pub enum Target<'a> {
    Grow(&'a mut Vec<u8>),
    Slice(&'a mut [u8]),
    Cells(&'a mut Vec<u32>, &'a mut Vec<i64>),
}

type Shape = (usize, u8, (usize, usize), bool);

/// Windows of a recording built while it streams, into a caller buffer (`fill`) or as event cells (`cells`).
#[pyclass(module = "event_vision_sdk", name = "WindowReader")]
pub struct PyWindowReader {
    src: std::sync::Mutex<Src>,
    s: Stacked,
    g: (usize, usize),
    eof: bool,
    finished: bool,
    events: u64,
    records: u64,
    ledger: Option<unievent_evidence::LossLedger>,
}

enum Src {
    Chunks(Box<dyn crate::source::ChunkSource>),
    Select { s: unievent_datasets::Hdf5Stream, runs: std::collections::VecDeque<(usize, usize, Option<i64>)> },
}

const PIECE: usize = 1 << 19;

pub fn plan_runs(index: &[[i64; 4]], unit: usize, records: usize, ends: &[i64], dt: i64, monotonic: bool) -> Option<Vec<(usize, usize, Option<i64>)>> {
    if !monotonic {
        let sorted = index.iter().all(|r| r[3] == 1) && index.windows(2).all(|w| w[1][1] >= w[0][2]);
        if !sorted {
            return None;
        }
    }
    let mut runs: Vec<(usize, usize, Option<i64>)> = Vec::new();
    let mut prior: Option<i64> = None;
    for (u, r) in index.iter().enumerate() {
        let (clo, chi) = match (monotonic, prior) {
            (true, Some(m)) => (m.max(r[0]), m.max(r[2])),
            _ => (r[1], r[2]),
        };
        let k = ends.partition_point(|&e| e < clo);
        if k < ends.len() && ends[k].saturating_sub(dt) <= chi {
            let (a, b) = (u * unit, ((u + 1) * unit).min(records));
            match runs.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => runs.push((a, b, prior)),
            }
        }
        prior = Some(prior.map_or(r[2], |m| m.max(r[2])));
    }
    Some(runs)
}

enum Dest<'a> {
    Slice(&'a mut [u8], usize),
    Cells(&'a mut Vec<u32>, &'a mut Vec<i64>),
}

impl PyWindowReader {
    fn pull(&mut self) -> Result<bool, String> {
        match self.src.get_mut().unwrap_or_else(|e| e.into_inner()) {
            Src::Chunks(src) => match src.next()? {
                Some(c) => match &c.cols {
                    crate::buf::Cols::Soa { x, y, p, t } => {
                        self.events += t.len() as u64;
                        self.s.feed(x.as_slice(), y.as_slice(), p.as_slice(), t.as_slice())?;
                        Ok(true)
                    }
                    crate::buf::Cols::Aos(_) => Err("WindowReader needs column chunks".into()),
                },
                None => Ok(false),
            },
            Src::Select { s, runs } => {
                let Some(run) = runs.front_mut() else { return Ok(false) };
                if s.records() - s.records_left() as usize != run.0 {
                    s.seek(run.0)?;
                }
                if let Some(m) = run.2.take() {
                    self.s.win.raise(m);
                }
                let want = (run.1 - run.0).min(PIECE);
                let (x, y, p, t) = s.next(want)?.ok_or("HDF5 stream ended inside a planned run")?;
                run.0 = s.records() - s.records_left() as usize;
                if run.0 >= run.1 {
                    runs.pop_front();
                }
                self.events += t.len() as u64;
                self.s.feed(&x, &y, &p, &t)?;
                Ok(true)
            }
        }
    }

    fn run(&mut self, max: usize, mut dest: Dest<'_>) -> Result<usize, String> {
        let mut got = 0;
        while got < max && !self.finished {
            got += match &mut dest {
                Dest::Slice(out, cell) => self.s.drain(self.eof, max - got, Target::Slice(&mut out[got * *cell..]))?,
                Dest::Cells(c, o) => self.s.drain(self.eof, max - got, Target::Cells(c, o))?,
            };
            if got == max {
                break;
            }
            if self.eof {
                self.finished = true;
                if let Src::Chunks(src) = self.src.get_mut().unwrap_or_else(|e| e.into_inner()) {
                    self.ledger = src.final_ledger();
                }
                break;
            }
            if !self.pull()? {
                self.eof = true;
            }
        }
        Ok(got)
    }
}

#[pymethods]
impl PyWindowReader {
    #[new]
    #[pyo3(signature = (recording, preset="rvt", *, select=false, index=None, downsample=1, **params))]
    fn new(py: Python<'_>, recording: &Bound<'_, crate::reader::Recording>, preset: &str, select: bool, index: Option<PyReadonlyArray2<'_, i64>>, downsample: u16, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let (pre, ends) = config(Some(preset), params)?;
        let open = recording.get().open.clone();
        if open.ns {
            return Err(PyValueError::new_err("WindowReader takes microsecond recordings"));
        }
        if downsample == 0 {
            return Err(PyValueError::new_err("downsample must be a positive integer"));
        }
        let f = downsample as usize;
        let g = ((open.geometry.0 as usize).div_ceil(f), (open.geometry.1 as usize).div_ceil(f));
        let sel_ends = ends.clone();
        let win = Windows::new(pre, g, ends).map_err(PyValueError::new_err)?;
        let given: Option<Vec<[i64; 4]>> = match index {
            Some(a) => {
                let a = a.as_array();
                if a.ncols() != 4 {
                    return Err(PyValueError::new_err("index must have shape (blocks, 4)"));
                }
                Some(a.rows().into_iter().map(|r| [r[0], r[1], r[2], r[3]]).collect())
            }
            None => None,
        };
        let (src, records) = py
            .detach(|| -> Result<(Src, u64), String> {
                if select {
                    let ends = sel_ends.ok_or("select=True needs ends")?;
                    let mut s = event_list(&open, "select=True")?;
                    let located = if given.is_none() && pre.monotonic { s.locate(&ends, pre.dt)? } else { None };
                    let planned = match located {
                        Some(runs) => Some(runs),
                        None => {
                            let idx = match given {
                                Some(i) => i,
                                None => s.time_index()?,
                            };
                            if idx.len() != s.records().div_ceil(s.unit()) {
                                return Err("index does not match this file's blocks".into());
                            }
                            plan_runs(&idx, s.unit(), s.records(), &ends, pre.dt, pre.monotonic)
                        }
                    };
                    if let Some(runs) = planned {
                        let n = s.records() as u64;
                        return Ok((Src::Select { s, runs: runs.into() }, n));
                    }
                }
                Ok((Src::Chunks(crate::reader::make_stream_source(&open, crate::buf::Layout::Soa, 0)?), 0))
            })
            .map_err(crate::read_error)?;
        let mut s = Stacked::new(win);
        s.div = downsample;
        Ok(Self { src: std::sync::Mutex::new(src), s, g, eof: false, finished: false, events: 0, records, ledger: None })
    }

    /// Write the next windows into `out` (uint8, shape (N, 2*bins, H, W)) and return how many were written.
    fn fill(&mut self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<usize> {
        let mut arr: numpy::PyReadwriteArrayDyn<'_, u8> = out.extract()?;
        let bins = self.s.win.pre.bins;
        let shape = arr.shape().to_vec();
        if shape.len() != 4 || shape[1..] != [2 * bins, self.g.1, self.g.0] {
            return Err(PyValueError::new_err(format!("out must be uint8 of shape (N, {}, {}, {}), not {shape:?}", 2 * bins, self.g.1, self.g.0)));
        }
        let cell = self.s.win.cell();
        let buf = arr.as_slice_mut().map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.detach(|| self.run(shape[0], Dest::Slice(buf, cell))).map_err(crate::read_error)
    }

    /// Return up to `max_windows` next windows as event cell indices and per-window offsets.
    #[pyo3(signature = (max_windows))]
    fn cells<'py>(&mut self, py: Python<'py>, max_windows: usize) -> PyResult<Bound<'py, PyTuple>> {
        let (mut c, mut o) = (Vec::new(), vec![0i64]);
        py.detach(|| self.run(max_windows, Dest::Cells(&mut c, &mut o))).map_err(crate::read_error)?;
        PyTuple::new(py, [PyArray1::from_vec(py, c).into_any(), PyArray1::from_vec(py, o).into_any()])
    }

    #[getter]
    fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        report_dict(py, &self.s.win.report, self.s.win.late)
    }

    /// The number of windows emitted so far.
    #[getter]
    fn windows(&self) -> usize {
        self.s.win.k
    }

    /// The number of events read from the file so far.
    #[getter]
    fn events(&self) -> u64 {
        self.events
    }

    /// Whether every window has been delivered.
    #[getter]
    fn done(&self) -> bool {
        self.finished
    }

    /// Whether only the blocks the windows need are decoded.
    #[getter]
    fn selective(&self) -> bool {
        matches!(*self.src.lock().unwrap_or_else(|e| e.into_inner()), Src::Select { .. })
    }

    /// Events left undecoded by a selective read, once it is done.
    #[getter]
    fn skipped(&self) -> u64 {
        if self.finished { self.records.saturating_sub(self.events) } else { 0 }
    }

    /// The shape of one window: (2*bins, H, W).
    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        (2 * self.s.win.pre.bins, self.g.1, self.g.0)
    }

    /// The source loss ledger, once the read is done.
    #[getter]
    fn ledger(&self, py: Python<'_>) -> PyResult<Option<Py<PyLedger>>> {
        self.ledger.clone().map(|l| Py::new(py, PyLedger::from_inner(l))).transpose()
    }
}

pub(crate) fn event_list(open: &crate::reader::Opening, what: &str) -> Result<unievent_datasets::Hdf5Stream, String> {
    if open.kind != crate::reader::Kind::Dataset {
        return Err(format!("{what} reads event-list HDF5 files"));
    }
    let options: unievent_datasets::Options = serde_json::from_str(&open.mode).map_err(|e| e.to_string())?;
    unievent_datasets::hdf5_stream(&open.path, options)?.ok_or_else(|| format!("{what} reads event-list HDF5 columns (contiguous, or 1-D chunks with at most one parallel filter) through libhdf5; when the columns are of that kind, libhdf5 did not load: set EVENT_VISION_SDK_HDF5_LIBRARY to its path or install h5py"))
}

/// Per-block time index of an event-list HDF5 recording, as (rows of first, min, max, sorted) and the block size.
#[pyfunction]
pub fn time_index<'py>(py: Python<'py>, recording: &Bound<'py, crate::reader::Recording>) -> PyResult<(Bound<'py, PyArray2<i64>>, usize)> {
    let open = recording.get().open.clone();
    let (rows, unit) = py
        .detach(|| -> Result<(Vec<[i64; 4]>, usize), String> {
            let mut s = event_list(&open, "time_index")?;
            Ok((s.time_index()?, s.unit()))
        })
        .map_err(crate::read_error)?;
    let flat: Vec<i64> = rows.iter().flatten().copied().collect();
    Ok((PyArray1::from_vec(py, flat).reshape([rows.len(), 4])?, unit))
}

#[allow(clippy::too_many_arguments)]
pub fn stacked_into(x: &[u16], y: &[u16], p: &[u8], t: &[i64], starts: &[i64], ends: &[i64], bins: usize, cutoff: u8, (w, h): (usize, usize), wrap: bool, out: &mut [u8]) -> Result<(), String> {
    let n = t.len();
    if x.len() != n || y.len() != n || p.len() != n {
        return Err("x, y, p and t must have equal length".into());
    }
    if starts.len() != ends.len() {
        return Err("starts and ends must have equal length".into());
    }
    if bins == 0 || bins > 255 {
        return Err("bins must be in 1..=255".into());
    }
    let cell = 2 * bins * w * h;
    if cell > u32::MAX as usize {
        return Err("one window must hold at most 2^32 cells".into());
    }
    if out.len() != starts.len() * cell {
        return Err("output size does not match windows x 2*bins x height x width".into());
    }
    for (k, (&s, &e)) in starts.iter().zip(ends).enumerate() {
        match (usize::try_from(s), usize::try_from(e)) {
            (Ok(s), Ok(e)) if s <= e && e <= n => {}
            _ => return Err(format!("window {k}: bounds {s}..{e} outside 0..{n}")),
        }
    }
    stack_windows(x, y, p, t, starts, ends, (bins, cutoff, (w, h), wrap), out, false)
}

#[allow(clippy::too_many_arguments)]
fn stack_windows(x: &[u16], y: &[u16], p: &[u8], t: &[i64], starts: &[i64], ends: &[i64], (bins, cutoff, (w, h), wrap): Shape, out: &mut [u8], zeroed: bool) -> Result<(), String> {
    let cell = 2 * bins * w * h;
    let mut touched = Vec::new();
    for (k, (&s, &e)) in starts.iter().zip(ends).enumerate() {
        let o = &mut out[k * cell..(k + 1) * cell];
        if !zeroed {
            o.fill(0);
        }
        touched.clear();
        for_each_cell(x, y, p, t, s as usize, e as usize, bins, (w, h), |i| {
            let c = &mut o[i as usize];
            *c = if wrap { c.wrapping_add(1) } else { c.saturating_add(1) };
            touched.push(i);
        });
        for &i in &touched {
            let c = &mut o[i as usize];
            if *c > cutoff {
                *c = cutoff;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn window_cells(x: &[u16], y: &[u16], p: &[u8], t: &[i64], s: usize, e: usize, bins: usize, g: (usize, usize), cells: &mut Vec<u32>) {
    cells.reserve(e - s);
    for_each_cell(x, y, p, t, s, e, bins, g, |i| cells.push(i));
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn for_each_cell(x: &[u16], y: &[u16], p: &[u8], t: &[i64], s: usize, e: usize, bins: usize, (w, h): (usize, usize), mut f: impl FnMut(u32)) {
    let (x, y, p, t) = (&x[s..e], &y[s..e], &p[s..e], &t[s..e]);
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    for i in 0..t.len() {
        if (x[i] as usize) < w && (y[i] as usize) < h {
            lo = lo.min(t[i]);
            hi = hi.max(t[i]);
        }
    }
    if lo > hi {
        return;
    }
    let span = hi.abs_diff(lo).max(1);
    let last = bins - 1;
    let thr: Vec<u64> = (0..=bins).map(|b| ((b as u128 * span as u128).div_ceil(bins as u128)) as u64).collect();
    let scale = bins as f64 / span as f64;
    let plane = w * h;
    for i in 0..t.len() {
        let (xi, yi) = (x[i] as usize, y[i] as usize);
        if xi >= w || yi >= h {
            continue;
        }
        let d = t[i].abs_diff(lo);
        let mut b = ((d as f64 * scale) as usize).min(last);
        while b < last && d >= thr[b + 1] {
            b += 1;
        }
        while b > 0 && d < thr[b] {
            b -= 1;
        }
        f((((p[i] as usize & 1) * bins + b) * plane + yi * w + xi) as u32);
    }
}

/// Windows `[starts[i], ends[i])` of `x, y, p, t` as a `(windows, 2*bins, H, W)` uint8 array (`bins` 1..255).
/// Each pixel count saturates at `cutoff`; with `wrap=True` it counts modulo 256 first and is then clipped to `cutoff`.
#[pyfunction]
#[pyo3(signature = (x, y, p, t, starts, ends, *, bins, cutoff, geometry, wrap=false))]
#[allow(clippy::too_many_arguments)]
pub fn stacked_histogram<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, u16>,
    y: PyReadonlyArray1<'py, u16>,
    p: PyReadonlyArray1<'py, u8>,
    t: PyReadonlyArray1<'py, i64>,
    starts: PyReadonlyArray1<'py, i64>,
    ends: PyReadonlyArray1<'py, i64>,
    bins: usize,
    cutoff: u8,
    geometry: (u16, u16),
    wrap: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let err = |e: numpy::AsSliceError| PyValueError::new_err(e.to_string());
    let (x, y, p, t) = (x.as_slice().map_err(err)?, y.as_slice().map_err(err)?, p.as_slice().map_err(err)?, t.as_slice().map_err(err)?);
    let (starts, ends) = (starts.as_slice().map_err(err)?, ends.as_slice().map_err(err)?);
    let (w, h) = (geometry.0 as usize, geometry.1 as usize);
    let shape = [starts.len(), 2 * bins, h, w];
    let mut out = vec![0u8; shape.iter().product()];
    py.detach(|| stacked_into(x, y, p, t, starts, ends, bins, cutoff, (w, h), wrap, &mut out)).map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out).reshape(shape)?.into_any())
}

#[cfg(test)]
mod tests {
    use super::*;
    use unievent_core::Geometry;
    use unievent_repr::{represent, Interp, Polarity, Repr, VoxelCfg};
    use unievent_stream::EventSlice;

    fn events(n: usize, seed: u64) -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>) {
        let mut s = seed;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (mut x, mut y, mut p, mut t) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut now = 1_000i64;
        for _ in 0..n {
            x.push((r() % 9) as u16);
            y.push((r() % 6) as u16);
            p.push((r() % 2) as u8);
            now += (r() % 40) as i64;
            t.push(now);
        }
        (x, y, p, t)
    }

    #[test]
    fn equals_voxel_nearest_split_clipped() {
        let (w, h, bins, cut) = (8usize, 5usize, 10usize, 10u8);
        let (x, y, p, t) = events(20_000, 0x9e37_79b9_7f4a_7c15);
        let bounds: Vec<(usize, usize)> = vec![(0, 0), (0, 1), (0, 900), (900, 5_000), (5_000, 20_000), (3, 4)];
        let (starts, ends): (Vec<i64>, Vec<i64>) = bounds.iter().map(|&(a, b)| (a as i64, b as i64)).unzip();
        let cell = 2 * bins * w * h;
        let mut out = vec![0u8; bounds.len() * cell];
        stacked_into(&x, &y, &p, &t, &starts, &ends, bins, cut, (w, h), false, &mut out).unwrap();
        let cfg = VoxelCfg { bins: bins as u16, interp: Interp::Nearest, polarity: Polarity::Split, ..VoxelCfg::default() };
        for (k, &(a, b)) in bounds.iter().enumerate() {
            let ev = EventSlice { x: &x[a..b], y: &y[a..b], p: &p[a..b], t: &t[a..b], geometry: Geometry::new(w as u16, h as u16) };
            let (v, _) = represent(&ev, &Repr::Voxel(cfg)).unwrap();
            let want: Vec<u8> = v.data.iter().map(|&c| c.min(cut as f32) as u8).collect();
            assert_eq!(&out[k * cell..(k + 1) * cell], &want[..], "window {k}");
        }
    }

    #[test]
    fn wrap_counts_modulo_256_then_clips() {
        let n = 300usize;
        let (x, y, p, t) = (vec![1u16; n], vec![0u16; n], vec![1u8; n], vec![5i64; n]);
        let mut out = vec![0u8; 2 * 2 * 2];
        stacked_into(&x, &y, &p, &t, &[0], &[n as i64], 2, 10, (2, 1), true, &mut out).unwrap();
        assert_eq!(out, vec![0, 0, 0, 0, 0, 10, 0, 0]);
        let m = 260usize;
        stacked_into(&x[..m], &y[..m], &p[..m], &t[..m], &[0], &[m as i64], 2, 10, (2, 1), true, &mut out).unwrap();
        assert_eq!(out[5], 4);
        stacked_into(&x[..m], &y[..m], &p[..m], &t[..m], &[0], &[m as i64], 2, 10, (2, 1), false, &mut out).unwrap();
        assert_eq!(out[5], 10);
    }

    #[test]
    fn refuses_bad_bounds() {
        let (x, y, p, t) = events(10, 7);
        let mut out = vec![0u8; 2 * 2 * 9 * 6];
        assert!(stacked_into(&x, &y, &p, &t, &[5], &[11], 2, 10, (9, 6), false, &mut out).is_err());
        assert!(stacked_into(&x, &y, &p, &t, &[6], &[5], 2, 10, (9, 6), false, &mut out).is_err());
    }

    fn grid(pre: Preset, x: &[u16], y: &[u16], p: &[u8], t: &[i64], ends: Option<Vec<i64>>) -> (Vec<u8>, usize, ReprReport) {
        let mut out = Vec::new();
        let win = Windows::new(pre, (9, 6), ends).unwrap();
        let (n, r, _) = stacked_whole(x, y, p, t, win, &mut out).unwrap();
        (out, n, r)
    }

    fn streamed(pre: Preset, x: &[u16], y: &[u16], p: &[u8], t: &[i64], ends: Option<Vec<i64>>, step: usize) -> (Vec<u8>, usize, ReprReport) {
        let mut s = Stacked::new(Windows::new(pre, (9, 6), ends).unwrap());
        let (mut out, mut n) = (Vec::new(), 0);
        for a in (0..t.len()).step_by(step) {
            let b = (a + step).min(t.len());
            n += s.push(&x[a..b], &y[a..b], &p[a..b], &t[a..b], &mut out).unwrap();
        }
        n += s.finish(&mut out).unwrap();
        (out, n, s.win.report)
    }

    fn small(dt: i64) -> Preset {
        Preset { dt, ..Preset::named("rvt").unwrap() }
    }

    #[test]
    fn rvt_grid_equals_voxel_per_window() {
        let (x, y, p, t) = events(5_000, 11);
        let pre = small(2_000);
        let (out, n, rep) = grid(pre, &x, &y, &p, &t, None);
        let last = *t.last().unwrap();
        assert_eq!(n as i64, last / 2_000 + 1);
        let cell = 2 * 10 * 9 * 6;
        for k in 0..n {
            let (a, b) = (t.partition_point(|&v| v < k as i64 * 2_000), t.partition_point(|&v| v < (k as i64 + 1) * 2_000));
            let mut want = vec![0u8; cell];
            stacked_into(&x, &y, &p, &t, &[a as i64], &[b as i64], 10, 10, (9, 6), false, &mut want).unwrap();
            assert_eq!(&out[k * cell..(k + 1) * cell], &want[..], "window {k}");
        }
        assert_eq!(rep.used, 5_000);
        assert_eq!(rep.out_of_geometry + rep.outside_window, 0);
    }

    #[test]
    fn stream_equals_whole_at_any_block_size() {
        let (x, y, p, t) = events(7_000, 5);
        for pre in [small(1_500), Preset { dt: 1_500, ..Preset::named("rvt_2024").unwrap() }] {
            let whole = grid(pre, &x, &y, &p, &t, None);
            for step in [1, 7, 333, 4_096, 7_000] {
                let s = streamed(pre, &x, &y, &p, &t, None, step);
                assert_eq!((&s.0, s.1), (&whole.0, whole.1), "step {step}");
                assert_eq!((s.2.used, s.2.outside_window, s.2.out_of_geometry), (whole.2.used, whole.2.outside_window, whole.2.out_of_geometry));
            }
        }
    }

    #[test]
    fn given_ends_close_windows_on_both_sides() {
        let (x, y, p, t) = events(3_000, 3);
        let pre = Preset { dt: 900, ..Preset::named("rvt_2024").unwrap() };
        let ends: Vec<i64> = (1..20).map(|k| 1_000 + k * 1_700).collect();
        let whole = grid(pre, &x, &y, &p, &t, Some(ends.clone()));
        assert_eq!(whole.1, ends.len());
        let cell = 2 * 10 * 9 * 6;
        for (k, &e) in ends.iter().enumerate() {
            let (a, b) = (t.partition_point(|&v| v < e - 900), t.partition_point(|&v| v <= e));
            let mut want = vec![0u8; cell];
            stacked_into(&x, &y, &p, &t, &[a as i64], &[b as i64], 10, 10, (9, 6), true, &mut want).unwrap();
            assert_eq!(&whole.0[k * cell..(k + 1) * cell], &want[..], "window {k}");
        }
        assert_eq!(streamed(pre, &x, &y, &p, &t, Some(ends), 97).0, whole.0);
    }

    #[test]
    fn rvt_2024_moves_backsteps_to_the_running_max() {
        let (x, y, p) = (vec![0u16, 1, 2, 3], vec![0u16; 4], vec![1u8; 4]);
        let t = vec![100i64, 300, 120, 400];
        let pre = Preset { dt: 200, bins: 2, ..Preset::named("rvt_2024").unwrap() };
        let fixed = vec![100i64, 300, 300, 400];
        let a = grid(pre, &x, &y, &p, &t, None);
        let b = grid(pre, &x, &y, &p, &fixed, None);
        assert_eq!(a.0, b.0);
        assert_eq!(streamed(pre, &x, &y, &p, &t, None, 1).0, a.0);
        let raw = grid(Preset { monotonic: false, ..pre }, &x, &y, &p, &t, None);
        assert_ne!(raw.0, a.0);
    }

    #[test]
    fn report_counts_geometry_and_gaps() {
        let x = vec![0u16, 20, 1, 2];
        let y = vec![0u16, 0, 0, 0];
        let p = vec![0u8; 4];
        let t = vec![0i64, 10, 20, 5_000];
        let ends = vec![50i64];
        let (_, n, r) = grid(Preset::named("rvt").unwrap(), &x, &y, &p, &t, Some(ends.clone()));
        assert_eq!((n, r.used, r.out_of_geometry, r.outside_window), (1, 2, 1, 1));
        let (_, _, s) = streamed(Preset::named("rvt").unwrap(), &x, &y, &p, &t, Some(ends), 1);
        assert_eq!((s.used, s.out_of_geometry, s.outside_window), (2, 1, 1));
    }

    #[test]
    fn presets_and_bad_settings() {
        assert!(Preset::named("rvt3").is_err());
        let r = Preset::named("rvt_2024").unwrap();
        assert!(r.wrap && r.monotonic && r.closed && r.bins == 10 && r.cutoff == 10 && r.dt == 50_000);
        assert!(Windows::new(Preset { dt: 0, ..r }, (2, 2), None).is_err());
        assert!(Windows::new(r, (2, 2), Some(vec![5, 3])).is_err());
    }

    fn oracle(pre: Preset, x: &[u16], y: &[u16], p: &[u8], t: &[i64]) -> Vec<u8> {
        let n = (*t.iter().max().unwrap()).div_euclid(pre.dt) + 1;
        let cell = 2 * pre.bins * 9 * 6;
        let mut out = vec![0u8; n as usize * cell];
        for k in 0..n {
            let (s, e) = (k * pre.dt, (k + 1) * pre.dt);
            let idx: Vec<usize> = (0..t.len()).filter(|&i| s <= t[i] && t[i] < e).collect();
            let (xs, ys, ps, ts): (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>) = (idx.iter().map(|&i| x[i]).collect(), idx.iter().map(|&i| y[i]).collect(), idx.iter().map(|&i| p[i]).collect(), idx.iter().map(|&i| t[i]).collect());
            let o = &mut out[k as usize * cell..(k as usize + 1) * cell];
            stacked_into(&xs, &ys, &ps, &ts, &[0], &[idx.len() as i64], pre.bins, pre.cutoff, (9, 6), pre.wrap, o).unwrap();
        }
        out
    }

    fn sums(out: &[u8], cell: usize) -> Vec<u64> {
        out.chunks(cell).map(|c| c.iter().map(|&v| v as u64).sum()).collect()
    }

    #[test]
    fn rvt_windows_follow_each_events_own_timestamp() {
        let pre = Preset::named("rvt").unwrap();
        let cell = 2 * pre.bins * 9 * 6;
        let (x, y, p) = (vec![0u16, 1, 2, 3], vec![0u16; 4], vec![0u8; 4]);
        let t = vec![49_999i64, 50_001, 49_998, 100_000];
        let whole = grid(pre, &x, &y, &p, &t, None);
        assert_eq!(sums(&whole.0, cell), vec![2, 1, 1]);
        assert_eq!(whole.0, oracle(pre, &x, &y, &p, &t));
        for step in [1, 2, 3, 4] {
            let s = streamed(pre, &x, &y, &p, &t, None, step);
            assert_eq!(sums(&s.0, cell), vec![2, 1, 1], "step {step}");
            assert_eq!((s.2.used, s.2.outside_window), (4, 0), "step {step}");
        }
        let (x, y, p, mut t) = events(6_000, 21);
        let mut s = 99u64;
        for v in t.iter_mut() {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            if s >> 60 == 0 {
                *v -= ((s >> 20) % 1_400) as i64;
            }
        }
        assert!(t.windows(2).filter(|w| w[1] < w[0]).count() > 100);
        let pre = small(1_500);
        let want = oracle(pre, &x, &y, &p, &t);
        let whole = grid(pre, &x, &y, &p, &t, None);
        assert_eq!(whole.0, want);
        let placed = t.iter().filter(|&&v| v >= 0).count() as u64;
        assert_eq!((whole.2.used, whole.2.outside_window), (placed, 6_000 - placed));
        for step in [1, 7, 333, 4_096, 6_000] {
            let s = streamed(pre, &x, &y, &p, &t, None, step);
            assert_eq!((s.0, s.2), (want.clone(), whole.2), "step {step}");
        }
    }

    #[test]
    fn whole_input_places_every_event_and_streaming_counts_only_events_past_the_allowance() {
        let (x, y, p, mut t) = events(5_000, 8);
        for (i, v) in t.iter_mut().enumerate() {
            if i % 97 == 50 {
                *v -= 9_000;
            }
        }
        let overlap: Vec<i64> = (1..40).map(|k| k * 700).collect();
        for (pre, ends) in [(small(1_500), None), (Preset { dt: 1_500, lateness: Some(0), ..small(1_500) }, None), (small(1_500), Some(overlap.clone())), (Preset { dt: 1_500, closed: true, ..small(1_500) }, Some(overlap))] {
            let mut out = Vec::new();
            let (n, rep, late) = stacked_whole(&x, &y, &p, &t, Windows::new(pre, (9, 6), ends.clone()).unwrap(), &mut out).unwrap();
            assert_eq!(late, 0);
            assert_eq!(rep.used + rep.out_of_geometry + rep.outside_window, 5_000);
            if ends.is_none() {
                assert_eq!(out, oracle(pre, &x, &y, &p, &t));
            }
            let mut first = None;
            for step in [1, 13, 500, 5_000] {
                let mut s = Stacked::new(Windows::new(pre, (9, 6), ends.clone()).unwrap());
                let mut o = Vec::new();
                let mut m = 0;
                for a in (0..t.len()).step_by(step) {
                    let b = (a + step).min(t.len());
                    m += s.push(&x[a..b], &y[a..b], &p[a..b], &t[a..b], &mut o).unwrap();
                }
                m += s.finish(&mut o).unwrap();
                let r = s.win.report;
                assert!(s.win.late > 0, "step {step}");
                assert_eq!(r.used + r.out_of_geometry + r.outside_window + s.win.late, 5_000, "step {step}");
                let got = (m, o, s.win.late, r.used, r.outside_window);
                match &first {
                    None => first = Some(got),
                    Some(f) => assert_eq!(&got, f, "step {step}"),
                }
                let wide = Preset { lateness: Some(10_000), ..pre };
                let s = streamed(wide, &x, &y, &p, &t, ends.clone(), step);
                assert_eq!((s.0, s.1, s.2), (out.clone(), n, rep), "step {step}");
            }
        }
    }

    fn backstepped(n: usize, seed: u64) -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>) {
        let (x, y, p, mut t) = events(n, seed);
        for i in (50..n).step_by(377) {
            t[i] -= 60;
        }
        (x, y, p, t)
    }

    fn limited(pre: Preset, x: &[u16], y: &[u16], p: &[u8], t: &[i64], ends: Option<Vec<i64>>, step: usize, cap: usize) -> Vec<u8> {
        let mut s = Stacked::new(Windows::new(pre, (9, 6), ends).unwrap());
        let cell = s.win.cell();
        let mut buf = vec![7u8; cap * cell];
        let mut out = Vec::new();
        let mut a = 0;
        let mut eof = false;
        loop {
            let n = s.drain(eof, cap, Target::Slice(&mut buf)).unwrap();
            out.extend_from_slice(&buf[..n * cell]);
            if n == cap {
                continue;
            }
            if eof {
                break;
            }
            if a >= t.len() {
                eof = true;
                continue;
            }
            let b = (a + step).min(t.len());
            s.feed(&x[a..b], &y[a..b], &p[a..b], &t[a..b]).unwrap();
            a = b;
        }
        out
    }

    #[test]
    fn filling_a_small_buffer_equals_one_pass() {
        let (x, y, p, t) = backstepped(6_000, 21);
        let ends: Vec<i64> = (1..30).map(|k| 900 + k * 2_300).collect();
        for pre in [small(1_500), Preset { dt: 1_500, ..Preset::named("rvt_2024").unwrap() }] {
            for e in [None, Some(ends.clone())] {
                let whole = streamed(pre, &x, &y, &p, &t, e.clone(), 4_096).0;
                for (step, cap) in [(1, 1), (97, 2), (500, 3), (6_000, 64)] {
                    assert_eq!(limited(pre, &x, &y, &p, &t, e.clone(), step, cap), whole, "step {step} cap {cap}");
                }
            }
        }
    }

    #[test]
    fn cells_count_to_the_dense_tensor() {
        let (mut x, mut y, p, t) = events(9_000, 13);
        for i in (0..9_000).step_by(11) {
            x[i] = 3;
            y[i] = 2;
        }
        x[5] = 40;
        for pre in [small(800), Preset { dt: 800, cutoff: 200, ..Preset::named("rvt_2024").unwrap() }] {
            let dense = grid(pre, &x, &y, &p, &t, None).0;
            let mut s = Stacked::new(Windows::new(pre, (9, 6), None).unwrap());
            s.feed(&x, &y, &p, &t).unwrap();
            let (mut c, mut o) = (Vec::new(), vec![0i64]);
            let n = s.drain(true, usize::MAX, Target::Cells(&mut c, &mut o)).unwrap();
            let cell = 2 * 10 * 9 * 6;
            let mut got = vec![0u8; n * cell];
            for k in 0..n {
                let mut cnt = vec![0u32; cell];
                for &i in &c[o[k] as usize..o[k + 1] as usize] {
                    cnt[i as usize] += 1;
                }
                for (g, &v) in got[k * cell..(k + 1) * cell].iter_mut().zip(&cnt) {
                    let v = if pre.wrap { v & 255 } else { v.min(255) };
                    *g = v.min(pre.cutoff as u32) as u8;
                }
            }
            assert_eq!(got, dense);
        }
    }

    fn index_of(t: &[i64], unit: usize) -> Vec<[i64; 4]> {
        t.chunks(unit)
            .map(|b| [b[0], *b.iter().min().unwrap(), *b.iter().max().unwrap(), b.windows(2).all(|w| w[1] >= w[0]) as i64])
            .collect()
    }

    fn selected(pre: Preset, x: &[u16], y: &[u16], p: &[u8], t: &[i64], ends: &[i64], unit: usize) -> (Vec<u8>, usize) {
        let runs = plan_runs(&index_of(t, unit), unit, t.len(), ends, pre.dt, pre.monotonic).unwrap();
        let mut s = Stacked::new(Windows::new(pre, (9, 6), Some(ends.to_vec())).unwrap());
        let mut out = Vec::new();
        let mut read = 0;
        for (a, b, prior) in runs {
            if let Some(m) = prior {
                s.win.raise(m);
            }
            s.feed(&x[a..b], &y[a..b], &p[a..b], &t[a..b]).unwrap();
            s.drain(false, usize::MAX, Target::Grow(&mut out)).unwrap();
            read += b - a;
        }
        s.drain(true, usize::MAX, Target::Grow(&mut out)).unwrap();
        (out, read)
    }

    #[test]
    fn selected_blocks_give_the_same_windows() {
        let (x, y, p, t) = events(20_000, 17);
        let (bx, by, bp, bt) = backstepped(20_000, 17);
        let span = *t.last().unwrap();
        let ends: Vec<i64> = vec![3_000, 3_100, 60_000, 61_000, span / 2, span - 10, span + 5_000];
        for pre in [small(700), Preset { dt: 700, ..Preset::named("rvt_2024").unwrap() }] {
            for unit in [64, 256, 1_000] {
                let full = grid(pre, &x, &y, &p, &t, Some(ends.clone())).0;
                let (sel, read) = selected(pre, &x, &y, &p, &t, &ends, unit);
                assert_eq!(sel, full, "unit {unit}");
                assert!(read < t.len() * unit / 1_000, "read {read} of {}", t.len());
            }
        }
        let pre = Preset { dt: 700, ..Preset::named("rvt_2024").unwrap() };
        let full = grid(pre, &bx, &by, &bp, &bt, Some(ends.clone())).0;
        assert_eq!(selected(pre, &bx, &by, &bp, &bt, &ends, 256).0, full);
        assert!(plan_runs(&index_of(&bt, 256), 256, bt.len(), &ends, 700, false).is_none());
    }
}
