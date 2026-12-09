//! `represent`: event count image, time surface and voxel grid from the representation crate. The request is the
//! parameters: unknown keyword arguments raise `TypeError`, so a parameter can never be silently dropped.

use crate::events::{event_slice, soa_ref, to_events};
use crate::ledger::PyLedger;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use unievent_repr::{
    represent as run_represent, represent_voxel_sparse, Decay, EventCountCfg, Interp, Normalize, Polarity, Repr, ReprError, ReprReport, SparseTensor, TimeRef, TimeSurfaceCfg, TimeWindow,
    VoxelCfg,
};

fn re(e: ReprError) -> PyErr {
    match e {
        ReprError::BadParam(s) => PyValueError::new_err(s),
        ReprError::BadInput(s) => PyValueError::new_err(s),
        e @ ReprError::OutOfMemory { .. } => PyMemoryError::new_err(e.to_string()),
        other => PyValueError::new_err(format!("{other:?}")),
    }
}

fn polarity(s: &str) -> PyResult<Polarity> {
    match s {
        "split" => Ok(Polarity::Split),
        "signed" => Ok(Polarity::Signed),
        "merged" => Ok(Polarity::Merged),
        o => Err(PyValueError::new_err(format!("polarity must be 'split', 'signed' or 'merged', not '{o}'"))),
    }
}

pub(crate) const KINDS: &[(&str, &str)] = &[
    ("count_image", "count_image"),
    ("time_surface", "time_surface"),
    ("voxel_grid", "voxel_grid"),
    ("event_frame_bins", "event_frame_bins"),
    ("hats", "hats"),
    ("event_count", "count_image"),
    ("frame", "count_image"),
    ("count", "count_image"),
    ("timesurface", "time_surface"),
    ("voxel", "voxel_grid"),
    ("histogram", "count_image"),
];

pub(crate) fn canonical(kind: &str) -> PyResult<&'static str> {
    KINDS.iter().find(|(a, _)| *a == kind).map(|(_, c)| *c).ok_or_else(|| {
        let list = |keep: fn(&str, &str) -> bool| {
            let v = KINDS.iter().filter(|(a, c)| keep(a, c)).map(|(a, _)| format!("'{a}'")).collect::<Vec<_>>();
            match v.split_last() { Some((l, r)) if !r.is_empty() => format!("{} or {l}", r.join(", ")), _ => v.join(", ") }
        };
        PyValueError::new_err(format!(
            "kind must be {} (also accepted: {}), not '{kind}'",
            list(|a, c| a == c),
            list(|a, c| a != c)
        ))
    })
}

/// The representation names `represent`, `event_vision_sdk.repr` and `Recording.represent` accept, each mapped to its canonical name.
#[pyfunction]
pub fn _representation_kinds<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (a, c) in KINDS {
        d.set_item(a, c)?;
    }
    Ok(d)
}

fn allowed(kind: &str) -> &'static [&'static str] {
    match kind {
        "count_image" => &["polarity", "window"],
        "event_frame_bins" => &["bins", "window"],
        "hats" => &["cell", "radius", "delta_t_us", "tau_us"],
        "time_surface" => &["polarity", "window", "tau_us", "t_ref", "decay"],
        _ => &["polarity", "window", "bins", "interp", "normalize", "sparse", "threads"],
    }
}

/// A voxel grid as indices and values of its nonzero cells.
#[pyclass(frozen, module = "event_vision_sdk", name = "SparseTensor")]
pub struct PySparse {
    t: SparseTensor,
}

#[pymethods]
impl PySparse {
    /// Dense shape: `(2, bins, H, W)` for split polarity, `(bins, H, W)` otherwise.
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.t.shape.clone()
    }
    /// Flat (C-order) indices of the nonzero cells, `uint32`.
    #[getter]
    fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.t.indices)
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, &self.t.values)
    }
    #[getter]
    fn nnz(&self) -> usize {
        self.t.nnz()
    }
    /// The same grid as a dense `float32` array (bit-identical to the dense path).
    fn to_dense<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let d = self.t.to_dense();
        PyArray1::from_vec(py, d.data).reshape(d.shape)
            .map(|a| a.into_any())
    }
    fn __repr__(&self) -> String {
        format!("SparseTensor(shape={:?}, nnz={})", self.t.shape, self.t.nnz())
    }
}

fn report_dict<'py>(py: Python<'py>, r: &ReprReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("used", r.used)?;
    d.set_item("out_of_geometry", r.out_of_geometry)?;
    d.set_item("outside_window", r.outside_window)?;
    Ok(d)
}

/// A representation of `events`.
///
/// `kind` is `"count_image"`, `"time_surface"`, `"voxel_grid"`, `"event_frame_bins"` or `"hats"`, the names `event_vision_sdk.repr` uses
/// (`"histogram"`, `"event_count"`, `"frame"` and `"voxel"` are accepted as aliases). `events` is an `Events`, a
/// structured array, an `(x, y, p, t)` tuple or a dict of columns (give `geometry` for bare columns). Parameters:
/// `polarity` (`"split"`, `"signed"`, `"merged"`), `window` (`(t0, t1)`, half open); time surface: `tau_us`,
/// `t_ref` (`None` = last event, or a time), `decay` (`"exp"`, `"linear"`); voxel: `bins`, `interp`
/// (`"bilinear"`, `"nearest"`), `normalize` (`None`, `"mean_std"`, `"max_abs"`), `sparse`, `threads`. Any other
/// keyword raises `TypeError`. `event_frame_bins`: `bins`, `window`; returns `(bins, 2, H, W)`. `hats`: `cell`, `radius`,
/// `delta_t_us`, `tau_us`. `preset="v0"` selects the legacy baseline parameter defaults for that kind.
///
/// Returns a C-ordered `float32` array that owns its memory (no copy out of the Rust buffer). Column events are
/// used in place; structured events are converted once (and cached on the `Events` object). `report=True` returns
/// `(array, {"used", "out_of_geometry", "outside_window"})`; `ledger=` adds those counts to a `Ledger` at stage
/// `Represent`. With `sparse=True` a voxel request returns a `SparseTensor`.
#[pyfunction]
#[pyo3(signature = (events, kind, *, geometry=None, ledger=None, report=false, preset=None, output=None, **params))]
#[allow(clippy::too_many_arguments)]
pub fn represent<'py>(
    py: Python<'py>,
    events: &Bound<'py, PyAny>,
    kind: &str,
    geometry: Option<(u16, u16)>,
    ledger: Option<&Bound<'py, PyLedger>>,
    report: bool,
    preset: Option<&str>,
    output: Option<&str>,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let dlpack = wants_dlpack(output)?;
    if kind == "stacked_histogram" || matches!(preset, Some("rvt" | "rvt_2024")) {
        no_dlpack(dlpack, "stacked_histogram")?;
        return crate::hist::represent_stacked(py, events, kind, geometry, ledger, report, preset, params);
    }
    match canonical(kind)? {
        "hats" => {
            no_dlpack(dlpack, "hats")?;
            return hats(py, events, geometry, ledger, report, params);
        }
        "event_frame_bins" => return frame_bins(py, events, geometry, ledger, report, preset, params, dlpack),
        _ => {}
    }
    let (kind, repr, sparse, threads) = request(py, kind, preset, params)?;
    let ev = to_events(py, events, geometry)?;
    let ev = ev.bind(py).get();
    same_geometry(geometry, ev.geometry)?;
    if kind == "time_surface" {
        ev.microseconds("represent('time_surface') with tau_us")?;
    }
    let g = ev.geometry;
    let piece = ev.soa()?;
    if sparse {
        no_dlpack(dlpack, "a sparse voxel grid")?;
        let Repr::Voxel(cfg) = repr else { return Err(PyTypeError::new_err("sparse is a voxel parameter")) };
        let (res, rep) = py
            .detach(|| {
                let r = soa_ref(&piece);
                represent_voxel_sparse(&event_slice(&r, g), &cfg, threads)
            })
            .map_err(re)?;
        record(ledger, &rep);
        let obj = Bound::new(py, PySparse { t: res })?.into_any();
        return finish(py, obj, report, &rep);
    }
    let (tensor, rep) = py
        .detach(|| {
            let r = soa_ref(&piece);
            let mut t = unievent_repr::Tensor { shape: Vec::new(), data: spare_f32() };
            unievent_repr::represent_into(&event_slice(&r, g), &repr, &mut t).map(|rep| (t, rep))
        })
        .map_err(re)?;
    record(ledger, &rep);
    let arr = if dlpack { dlpack_array(py, tensor.data, &tensor.shape)? } else { pooled_array(py, tensor)? };
    finish(py, arr, report, &rep)
}

/// `output=None` or `"numpy"` gives a NumPy array, `"dlpack"` a `DLPackBuffer` that owns the moved tensor.
pub(crate) fn wants_dlpack(output: Option<&str>) -> PyResult<bool> {
    match output {
        None | Some("numpy") => Ok(false),
        Some("dlpack") => Ok(true),
        Some(o) => Err(PyValueError::new_err(format!("output must be 'numpy' or 'dlpack', not '{o}'"))),
    }
}

fn no_dlpack(dlpack: bool, what: &str) -> PyResult<()> {
    if dlpack {
        return Err(PyTypeError::new_err(format!("output='dlpack' covers count_image, time_surface, voxel_grid and event_frame_bins, not {what}")));
    }
    Ok(())
}

pub(crate) fn dlpack_array<'py>(py: Python<'py>, data: Vec<f32>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(Bound::new(py, crate::dlpack::DLPackBuffer::new(crate::dlpack::DlPackContext::owned(data, shape)?))?.into_any())
}

const SPARE_MIN: usize = 1 << 18;
const SPARE_MAX: usize = 4;
static SPARE: std::sync::Mutex<(u32, Vec<Vec<f32>>)> = std::sync::Mutex::new((0, Vec::new()));

fn spare_f32() -> Vec<f32> {
    let Ok(mut g) = SPARE.try_lock() else { return Vec::new() };
    let me = std::process::id();
    if g.0 != me {
        *g = (me, Vec::new());
    }
    g.1.pop().unwrap_or_default()
}

fn give_f32(mut v: Vec<f32>) {
    if v.capacity() < SPARE_MIN {
        return;
    }
    let Ok(mut g) = SPARE.try_lock() else { return };
    if g.0 != std::process::id() {
        return;
    }
    v.clear();
    g.1.push(v);
    if g.1.len() > SPARE_MAX {
        let i = (0..g.1.len()).min_by_key(|&i| g.1[i].capacity()).unwrap_or(0);
        g.1.swap_remove(i);
    }
}

#[pyclass(frozen, module = "event_vision_sdk._native", name = "_TensorOwner")]
struct TensorOwner {
    ptr: usize,
    len: usize,
    cap: usize,
}

impl Drop for TensorOwner {
    fn drop(&mut self) {
        give_f32(unsafe { Vec::from_raw_parts(self.ptr as *mut f32, self.len, self.cap) });
    }
}

pub(crate) fn pooled_array<'py>(py: Python<'py>, t: unievent_repr::Tensor) -> PyResult<Bound<'py, PyAny>> {
    if t.data.capacity() < SPARE_MIN {
        return Ok(PyArray1::from_vec(py, t.data).reshape(t.shape)?.into_any());
    }
    let mut v = std::mem::ManuallyDrop::new(t.data);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    let owner = Bound::new(py, TensorOwner { ptr: ptr as usize, len, cap })?;
    let view = unsafe { numpy::ndarray::ArrayViewMut1::from_shape_ptr(len, ptr) };
    let arr = unsafe { PyArray1::borrow_from_array(&view, owner.into_any()) };
    Ok(arr.reshape(t.shape)?.into_any())
}

fn checked<'py>(py: Python<'py>, kind: &str, params: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    if let Some(p) = params {
        for (k, v) in p.iter() {
            let k: String = k.extract()?;
            if !allowed(kind).contains(&k.as_str()) {
                return Err(PyTypeError::new_err(format!("represent('{kind}') got an unexpected keyword argument '{k}' (it takes: {})", allowed(kind).join(", "))));
            }
            if !v.is_none() {
                d.set_item(k, v)?;
            }
        }
    }
    Ok(d)
}

fn hats<'py>(py: Python<'py>, events: &Bound<'py, PyAny>, geometry: Option<(u16, u16)>, ledger: Option<&Bound<'py, PyLedger>>, report: bool, params: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
    if report || ledger.is_some() {
        return Err(PyTypeError::new_err("represent('hats') takes neither report= nor ledger="));
    }
    let p = checked(py, "hats", params)?;
    let get = |k: &str| p.get_item(k);
    let cell = get("cell")?.map(|v| v.extract()).transpose()?.unwrap_or(10);
    let radius = get("radius")?.map(|v| v.extract()).transpose()?.unwrap_or(3);
    let delta_t_us = get("delta_t_us")?.map(|v| v.extract()).transpose()?.unwrap_or(100_000);
    let tau_us = get("tau_us")?.map(|v| v.extract()).transpose()?.unwrap_or(1_000_000.0);
    crate::ops::_hats(py, events, geometry, cell, radius, delta_t_us, tau_us)
}

#[allow(clippy::too_many_arguments)]
fn frame_bins<'py>(py: Python<'py>, events: &Bound<'py, PyAny>, geometry: Option<(u16, u16)>, ledger: Option<&Bound<'py, PyLedger>>, report: bool, preset: Option<&str>, params: Option<&Bound<'py, PyDict>>, dlpack: bool) -> PyResult<Bound<'py, PyAny>> {
    let p = checked(py, "event_frame_bins", params)?;
    if p.get_item("bins")?.is_none() {
        p.set_item("bins", 10)?;
    }
    p.set_item("interp", "nearest")?;
    p.set_item("polarity", "split")?;
    let (_, repr, _, _) = request(py, "voxel_grid", preset, Some(&p))?;
    let ev = to_events(py, events, geometry)?;
    let ev = ev.bind(py).get();
    same_geometry(geometry, ev.geometry)?;
    let g = ev.geometry;
    let piece = ev.soa()?;
    let (tensor, rep) = py
        .detach(|| {
            let r = soa_ref(&piece);
            run_represent(&event_slice(&r, g), &repr)
        })
        .map_err(re)?;
    record(ledger, &rep);
    let [two, bins, h, w] = tensor.shape[..] else { return Err(PyValueError::new_err("event_frame_bins expects a (2, bins, H, W) voxel")) };
    let plane = h * w;
    let mut out = vec![0f32; tensor.data.len()];
    for c in 0..two {
        for b in 0..bins {
            let (src, dst) = ((c * bins + b) * plane, (b * two + c) * plane);
            out[dst..dst + plane].copy_from_slice(&tensor.data[src..src + plane]);
        }
    }
    let arr = if dlpack { dlpack_array(py, out, &[bins, two, h, w])? } else { PyArray1::from_vec(py, out).reshape(vec![bins, two, h, w])?.into_any() };
    finish(py, arr, report, &rep)
}

/// The request `represent` makes of its keyword arguments: the kind's canonical name, the representation, and the
/// voxel-only `sparse` and `threads`.
pub(crate) fn request<'py>(py: Python<'py>, kind: &str, preset: Option<&str>, params: Option<&Bound<'py, PyDict>>) -> PyResult<(&'static str, Repr, bool, usize)> {
    let kind = match canonical(kind)? {
        "count_image" => "count_image",
        "time_surface" => "time_surface",
        "voxel_grid" => "voxel_grid",
        o => return Err(PyValueError::new_err(format!("Recording.represent builds 'count_image', 'time_surface' or 'voxel_grid'; for '{o}' use represent(recording.read(), '{o}')"))),
    };
    let v0 = match preset {
        None => false,
        Some("v0") => true,
        Some(o) => return Err(PyValueError::new_err(format!("preset must be 'v0', not '{o}'"))),
    };
    let empty = PyDict::new(py);
    let params = params.unwrap_or(&empty);
    for k in params.keys() {
        let k: String = k.extract()?;
        if !allowed(kind).contains(&k.as_str()) {
            return Err(PyTypeError::new_err(format!("represent('{kind}') got an unexpected keyword argument '{k}' (it takes: {})", allowed(kind).join(", "))));
        }
    }
    let get = |k: &str| -> PyResult<Option<Bound<'py, PyAny>>> { Ok(params.get_item(k)?.filter(|v| !v.is_none())) };
    let pol = get("polarity")?.map(|v| v.extract::<String>().and_then(|s| polarity(&s))).transpose()?;
    let window = match get("window")? {
        None => None,
        Some(w) => {
            let t = w.cast::<PyTuple>().map_err(|_| PyTypeError::new_err("window must be a (t0, t1) tuple"))?;
            if t.len() != 2 {
                return Err(PyValueError::new_err("window must be a (t0, t1) tuple"));
            }
            Some(TimeWindow::Range { t0: t.get_item(0)?.extract()?, t1: t.get_item(1)?.extract()? })
        }
    };
    let mut sparse = false;
    let mut threads = 1usize;
    let repr = match kind {
        "count_image" => {
            let mut c = if v0 { EventCountCfg::event_vision_sdk_v0() } else { EventCountCfg::default() };
            if let Some(p) = pol {
                c.polarity = p;
            }
            if let Some(w) = window {
                c.window = w;
            }
            Repr::EventCount(c)
        }
        "time_surface" => {
            let mut c = if v0 { TimeSurfaceCfg::event_vision_sdk_v0() } else { TimeSurfaceCfg::default() };
            if let Some(p) = pol {
                c.polarity = p;
            }
            if let Some(w) = window {
                c.window = w;
            }
            if let Some(v) = get("tau_us")? {
                c.tau_us = v.extract()?;
            }
            // t_ref=None means "the last event", which is also the default
            if let Some(v) = get("t_ref")? {
                c.t_ref = match v.extract::<String>() {
                    Ok(s) if s == "last" => TimeRef::LastEvent,
                    Ok(s) => return Err(PyValueError::new_err(format!("t_ref must be None, 'last' or a time, not '{s}'"))),
                    Err(_) => TimeRef::At(v.extract()?),
                };
            }
            if let Some(v) = get("decay")? {
                c.decay = match v.extract::<String>()?.as_str() {
                    "exp" | "exponential" => Decay::Exponential,
                    "linear" => Decay::Linear,
                    o => return Err(PyValueError::new_err(format!("decay must be 'exp' or 'linear', not '{o}'"))),
                };
            }
            Repr::TimeSurface(c)
        }
        _ => {
            let mut c = if v0 { VoxelCfg::event_vision_sdk_v0() } else { VoxelCfg::default() };
            if let Some(p) = pol {
                c.polarity = p;
            }
            if let Some(w) = window {
                c.window = w;
            }
            if let Some(v) = get("bins")? {
                c.bins = v.extract()?;
            }
            if let Some(v) = get("interp")? {
                c.interp = match v.extract::<String>()?.as_str() {
                    "nearest" => Interp::Nearest,
                    "bilinear" => Interp::Bilinear,
                    o => return Err(PyValueError::new_err(format!("interp must be 'nearest' or 'bilinear', not '{o}'"))),
                };
            }
            if let Some(v) = get("normalize")? {
                c.normalize = match v.extract::<String>()?.as_str() {
                    "mean_std" => Normalize::MeanStdNonZero,
                    "max_abs" => Normalize::MaxAbs,
                    "none" => Normalize::None,
                    o => return Err(PyValueError::new_err(format!("normalize must be None, 'mean_std' or 'max_abs', not '{o}'"))),
                };
            }
            if let Some(v) = get("sparse")? {
                sparse = v.extract()?;
            }
            if let Some(v) = get("threads")? {
                threads = v.extract()?;
            }
            Repr::Voxel(c)
        }
    };
    Ok((kind, repr, sparse, threads))
}

pub(crate) fn same_geometry(given: Option<(u16, u16)>, actual: (u16, u16)) -> PyResult<()> {
    match given {
        Some(g) if g != actual => Err(PyValueError::new_err(format!("geometry {g:?} differs from the events' {actual:?}"))),
        _ => Ok(()),
    }
}

pub(crate) fn record(ledger: Option<&Bound<'_, PyLedger>>, rep: &ReprReport) {
    if let Some(l) = ledger {
        l.get().update(|l| rep.record(l));
    }
}

pub(crate) fn finish<'py>(py: Python<'py>, obj: Bound<'py, PyAny>, report: bool, rep: &ReprReport) -> PyResult<Bound<'py, PyAny>> {
    if report {
        Ok(PyTuple::new(py, [obj, report_dict(py, rep)?.into_any()])?.into_any())
    } else {
        Ok(obj)
    }
}
