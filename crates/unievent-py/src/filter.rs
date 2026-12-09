//! `Filter`: the filter-k kernels (region of interest, pixel mask, background-activity filter) over an owned state.

use crate::buf::{rec_pool, Rec, Vecs};
use crate::events::{aos_view, to_events};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::{Arc, Mutex};
use unievent_core::EventCD;
use unievent_filter_k::{Adaptive, Baf, Config, Error, Filter, Neighbourhood, Roi, Tick, Window};

fn fe(e: Error) -> PyErr {
    PyValueError::new_err(match e {
        Error::EmptyRoi => "the region of interest is empty".to_string(),
        Error::RoiTooLarge => "the region of interest's state does not fit this target".to_string(),
        Error::StateBuffer { need, got } => format!("state buffer too small ({got} < {need})"),
        Error::MaskBuffer { need, got } => format!("mask too small ({got} words < {need})"),
        Error::KeepBuffer { need, got } => format!("keep buffer too small ({got} < {need})"),
        Error::Support { min_support, neighbours } => format!("min_support {min_support} is not between 1 and {neighbours} for this neighbourhood"),
        Error::WindowTooWide { dt, limit } => format!("window of {dt} ticks is wider than this tick width serves ({limit}); use tick='u32' or 'u64'"),
        Error::Adaptive => "adaptive window: period and k must be positive, history 1 to 16, dt_min at most dt_max".to_string(),
        other => format!("filter configuration rejected: {other:?}"),
    })
}

fn allocation_error(error: std::collections::TryReserveError) -> PyErr {
    PyMemoryError::new_err(format!("filter buffer allocation failed: {error}"))
}

fn filled<T: Clone>(len: usize, value: T) -> PyResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(allocation_error)?;
    out.resize(len, value);
    Ok(out)
}

fn copy_slice<T: Copy>(slice: &[T]) -> PyResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(slice.len()).map_err(allocation_error)?;
    out.extend_from_slice(slice);
    Ok(out)
}

/// Everything a configuration holds, in owned form.
#[derive(Clone)]
pub(crate) struct Cfg {
    roi: Roi,
    pub(crate) mask: Option<Vec<u32>>,
    pub(crate) baf: Option<Baf>,
}

struct Core<T: Tick + Default + 'static> {
    filter: Option<Filter<'static, 'static, T>>,
    state: Vec<T>,
    mask: Option<Vec<u32>>,
}

// SAFETY: Core owns the allocations the filter borrows; only this Core accesses them, behind a Mutex.
unsafe impl<T: Tick + Default + 'static> Send for Core<T> {}

impl<T: Tick + Default + 'static> Core<T> {
    fn new(width: u16, height: u16, cfg: &Cfg) -> PyResult<Self> {
        let full = Roi { x: 0, y: 0, width, height };
        let need = Filter::<T>::state_len(full).ok_or(Error::RoiTooLarge).map_err(fe)?;
        let state = filled(need, T::default())?;
        let mut c = Core { filter: None, state, mask: None };
        c.set(cfg)?;
        Ok(c)
    }

    /// Builds the filter for `cfg` over the existing state (fresh state: nothing carried over).
    fn set(&mut self, cfg: &Cfg) -> PyResult<()> {
        let mask = cfg.mask.as_deref().map(copy_slice).transpose()?;
        self.filter = None;
        self.mask = mask;
        // SAFETY: these Vec allocations never grow or move while borrowed by the filter, which is
        // dropped before replacing their storage. Core exclusively accesses the state behind a Mutex.
        let (st, mk): (&'static mut [T], Option<&'static [u32]>) = unsafe {
            (std::slice::from_raw_parts_mut(self.state.as_mut_ptr(), self.state.len()),
             self.mask.as_ref().map(|m| std::slice::from_raw_parts(m.as_ptr(), m.len())))
        };
        self.filter = Some(Filter::new(Config { roi: cfg.roi, mask: mk, baf: cfg.baf }, st).map_err(fe)?);
        Ok(())
    }

    /// Switches configuration while retaining the history and counters. On error nothing changes.
    fn reconfigure(&mut self, cfg: &Cfg) -> PyResult<()> {
        let new_mask = cfg.mask.as_deref().map(copy_slice).transpose()?;
        // SAFETY: the allocation remains owned here until configure succeeds, then by self.mask.
        // A failed configure retains the old borrow, so the refused new allocation can be dropped.
        let mk: Option<&'static [u32]> = new_mask.as_ref().map(|m| unsafe {
            std::slice::from_raw_parts(m.as_ptr(), m.len())
        });
        self.filter().configure(Config { roi: cfg.roi, mask: mk, baf: cfg.baf }).map_err(fe)?;
        self.mask = new_mask;
        Ok(())
    }

    fn filter(&mut self) -> &mut Filter<'static, 'static, T> {
        self.filter.as_mut().expect("a Core always holds a filter after a successful set")
    }
}

impl<T: Tick + Default + 'static> Drop for Core<T> {
    fn drop(&mut self) {
        // End the borrows before the owned storage is freed.
        self.filter = None;
    }
}

enum Inner {
    U16(Core<u16>),
    U32(Core<u32>),
    U64(Core<u64>),
}

macro_rules! core {
    ($self:expr, $c:ident => $e:expr) => {
        match $self {
            Inner::U16($c) => $e,
            Inner::U32($c) => $e,
            Inner::U64($c) => $e,
        }
    };
}

fn parse_neighbourhood(s: &str) -> PyResult<Neighbourhood> {
    match s {
        "block" | "8" => Ok(Neighbourhood::Block),
        "cross" | "4" => Ok(Neighbourhood::Cross),
        o => Err(PyValueError::new_err(format!("neighbourhood must be 'block' or 'cross', not '{o}'"))),
    }
}

fn only_keys(d: &Bound<'_, PyDict>, allowed: &[&str], what: &str) -> PyResult<()> {
    for k in d.keys() {
        let k: String = k.extract()?;
        if !allowed.contains(&k.as_str()) {
            return Err(PyTypeError::new_err(format!("{what}: unknown key '{k}' (allowed: {})", allowed.join(", "))));
        }
    }
    Ok(())
}

fn parse_baf(o: &Bound<'_, PyAny>) -> PyResult<Option<Baf>> {
    if o.is_none() {
        return Ok(None);
    }
    let d = o.cast::<PyDict>().map_err(|_| PyTypeError::new_err("baf must be a dict or None"))?;
    only_keys(d, &["neighbourhood", "min_support", "window"], "baf")?;
    let nb = match d.get_item("neighbourhood")? {
        Some(v) => parse_neighbourhood(&v.extract::<String>()?)?,
        None => Neighbourhood::Block,
    };
    let min_support: u8 = match d.get_item("min_support")? {
        Some(v) => v.extract()?,
        None => 1,
    };
    let window = match d.get_item("window")? {
        None => Window::Fixed { dt: 5000 },
        Some(v) => {
            if let Ok(dt) = v.extract::<u32>() {
                Window::Fixed { dt }
            } else {
                let w = v.cast::<PyDict>().map_err(|_| PyTypeError::new_err("baf window is a number of ticks or a dict(period, history, k, dt_min, dt_max)"))?;
                only_keys(w, &["period", "history", "k", "dt_min", "dt_max"], "baf window")?;
                let get = |k: &str, default: u32| -> PyResult<u32> { w.get_item(k)?.map_or(Ok(default), |v| v.extract()) };
                let history = u8::try_from(get("history", 10)?)
                    .map_err(|_| PyValueError::new_err("adaptive history must be between 1 and 16"))?;
                Window::Adaptive(Adaptive { period: get("period", 1_000_000)?, history, k: get("k", 50_000)?, dt_min: get("dt_min", 5_000)?, dt_max: get("dt_max", 50_000)? })
            }
        }
    };
    Ok(Some(Baf { neighbourhood: nb, min_support, window }))
}

pub(crate) fn parse_cfg(width: u16, height: u16, roi: Option<(u16, u16, u16, u16)>, mask: Option<&Bound<'_, PyAny>>, baf: Option<&Bound<'_, PyAny>>) -> PyResult<Cfg> {
    let roi = match roi {
        Some((x, y, w, h)) => {
            if w == 0 || h == 0 || x as u32 + w as u32 > width as u32 || y as u32 + h as u32 > height as u32 {
                return Err(PyValueError::new_err(format!("roi {:?} does not lie inside the {width}x{height} sensor", (x, y, w, h))));
            }
            Roi { x, y, width: w, height: h }
        }
        None => Roi { x: 0, y: 0, width, height },
    };
    let mask = match mask {
        Some(m) if !m.is_none() => {
            let np = m.py().import("numpy")?;
            let a = np.call_method1("asarray", (m,))?.call_method1("astype", ("bool",))?;
            let shape: Vec<usize> = a.getattr("shape")?.extract()?;
            if shape != [roi.height as usize, roi.width as usize] {
                return Err(PyValueError::new_err(format!("mask must have shape (roi height, roi width) = ({}, {}), not {shape:?}", roi.height, roi.width)));
            }
            let flat = a.call_method0("ravel")?;
            let ro: PyReadonlyArray1<bool> = flat.extract()?;
            let bits = ro.as_array();
            let mut words = filled(bits.len().div_ceil(32), 0u32)?;
            for (i, b) in bits.iter().enumerate() {
                if *b {
                    words[i / 32] |= 1 << (i % 32);
                }
            }
            Some(words)
        }
        _ => None,
    };
    let baf = match baf {
        Some(b) => parse_baf(b)?,
        None => None,
    };
    Ok(Cfg { roi, mask, baf })
}

fn tick_of(s: &str) -> PyResult<u32> {
    match s {
        "u16" => Ok(16),
        "u32" => Ok(32),
        "u64" => Ok(64),
        o => Err(PyValueError::new_err(format!("tick must be 'u16', 'u32' or 'u64', not '{o}'"))),
    }
}

/// Region of interest, pixel mask and background-activity filter over a state this object owns.
///
/// Events are judged in stream order and the state carries from call to call, so a stream may be fed in slices:
/// the result does not depend on how it is cut. `run(events)` returns one boolean per event (`True` = kept);
/// `apply(events)` returns the kept events. Structured arrays of `EVENT_DTYPE` and AoS `Events` are used in place;
/// anything else is converted once. `counts` always closes: `admitted == kept + outside_roi + masked + unsupported
/// + unsupported_uncertain`. Call `gap()` when events were lost between two calls and `reset()` when the sensor
/// clock restarted.
#[pyclass(module = "event_vision_sdk", name = "Filter")]
pub struct PyFilter {
    inner: Mutex<Inner>,
    width: u16,
    height: u16,
    tick: u32,
}

#[pymethods]
impl PyFilter {
    /// `roi=(x, y, w, h)`; `mask` a boolean array shaped like the ROI where `True` switches a pixel off;
    /// `baf=dict(neighbourhood="block"|"cross", min_support=1, window=ticks | dict(period, history, k, dt_min,
    /// dt_max))`; `tick` the width of the stored times (`"u16"`, `"u32"`, `"u64"`).
    #[new]
    #[pyo3(signature = (width, height, *, roi=None, mask=None, baf=None, tick="u32"))]
    fn new(width: u16, height: u16, roi: Option<(u16, u16, u16, u16)>, mask: Option<&Bound<'_, PyAny>>, baf: Option<&Bound<'_, PyAny>>, tick: &str) -> PyResult<PyFilter> {
        let bits = tick_of(tick)?;
        let cfg = parse_cfg(width, height, roi, mask, baf)?;
        let inner = match bits {
            16 => Inner::U16(Core::new(width, height, &cfg)?),
            32 => Inner::U32(Core::new(width, height, &cfg)?),
            _ => Inner::U64(Core::new(width, height, &cfg)?),
        };
        Ok(PyFilter { inner: Mutex::new(inner), width, height, tick: bits })
    }

    /// Judges `events` in order; returns a boolean array, one flag per event.
    fn run<'py>(&self, py: Python<'py>, events: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let keep = self.judge(py, events, false)?.0;
        Ok(PyArray1::from_vec(py, keep))
    }

    /// The kept events, as a new structured array.
    fn apply<'py>(&self, py: Python<'py>, events: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let (_, kept) = self.judge(py, events, true)?;
        let v = kept.expect("apply asked for the kept events");
        let mono = v.windows(2).all(|w| w[0].t <= w[1].t);
        let piece = crate::buf::Piece::whole(Arc::new(Vecs::Aos(v).seal(mono, (self.width, self.height))));
        Ok(aos_view(py, &piece)?.into_any())
    }

    /// Data was lost between the last event and the next.
    fn gap(&self) {
        let mut g = self.lock();
        core!(&mut *g, c => c.filter().gap())
    }

    /// The sensor clock restarted: times after this call are not comparable with times before.
    fn reset(&self) {
        let mut g = self.lock();
        core!(&mut *g, c => c.filter().reset())
    }

    /// Replaces the configuration (same keywords as the constructor; unmentioned ones return to their defaults).
    /// Events after this call are judged under it. The per-pixel history is kept when the ROI is unchanged and
    /// the BAF was already on. On error nothing changes.
    #[pyo3(signature = (*, roi=None, mask=None, baf=None))]
    fn configure(&self, roi: Option<(u16, u16, u16, u16)>, mask: Option<&Bound<'_, PyAny>>, baf: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let cfg = parse_cfg(self.width, self.height, roi, mask, baf)?;
        let mut g = self.lock();
        core!(&mut *g, c => c.reconfigure(&cfg))
    }

    /// Counters since construction: `admitted`, `kept`, `outside_roi`, `masked`, `unsupported`,
    /// `unsupported_uncertain`, `undeclared_resets`, `excluded` and `closes` (always true).
    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut g = self.lock();
        let c = core!(&mut *g, c => c.filter().counts());
        let d = PyDict::new(py);
        d.set_item("admitted", c.admitted)?;
        d.set_item("kept", c.kept)?;
        d.set_item("outside_roi", c.outside_roi)?;
        d.set_item("masked", c.masked)?;
        d.set_item("unsupported", c.unsupported)?;
        d.set_item("unsupported_uncertain", c.unsupported_uncertain)?;
        d.set_item("undeclared_resets", c.undeclared_resets)?;
        d.set_item("excluded", c.excluded())?;
        d.set_item("closes", c.closes())?;
        Ok(d)
    }

    /// The window the next event gets, in ticks.
    #[getter]
    fn dt(&self) -> u32 {
        let mut g = self.lock();
        core!(&mut *g, c => c.filter().dt())
    }

    /// Closed windows the adaptive estimator keeps, oldest first, as `(index, events, active)`.
    #[getter]
    fn history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut g = self.lock();
        let h: Vec<(i64, u64, u64)> = core!(&mut *g, c => c.filter().history().iter().map(|w| (w.index, w.events, w.active)).collect());
        PyList::new(py, h)
    }

    fn __repr__(&self) -> String {
        format!("Filter({}x{}, tick=u{})", self.width, self.height, self.tick)
    }
}

impl PyFilter {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Flags for `events`, and the kept events when asked.
    fn judge(&self, py: Python<'_>, events: &Bound<'_, PyAny>, collect: bool) -> PyResult<(Vec<bool>, Option<Vec<Rec>>)> {
        // Only Events owns immutable storage. A NumPy readonly flag cannot revoke writable aliases.
        if let Ok(e) = events.extract::<PyRef<'_, crate::events::Events>>() {
            e.microseconds("Filter")?;
            return self.judge_piece(py, &e.aos()?, collect);
        }
        let direct: Option<PyReadonlyArray1<Rec>> = events.extract().ok();
        let owned;
        match direct.as_ref().map(|a| a.as_slice()) {
            Some(Ok(s)) => {
                let copy = copy_slice(s)?;
                self.judge_slice(py, &copy, collect)
            }
            _ => {
                owned = to_events(py, events, Some((self.width, self.height)))?;
                let e = owned.bind(py).get();
                let piece = e.aos()?;
                // keep the piece alive for the duration of the call
                self.judge_piece(py, &piece, collect)
            }
        }
    }

    fn judge_piece(&self, py: Python<'_>, piece: &crate::buf::Piece, collect: bool) -> PyResult<(Vec<bool>, Option<Vec<Rec>>)> {
        match &piece.data.cols {
            crate::buf::Cols::Aos(b) => self.judge_slice(py, &b.as_slice()[piece.off..piece.off + piece.len], collect),
            _ => Err(PyTypeError::new_err("internal: an AoS piece was expected")),
        }
    }

    fn judge_slice(&self, py: Python<'_>, recs: &[Rec], collect: bool) -> PyResult<(Vec<bool>, Option<Vec<Rec>>)> {
        // SAFETY: Rec and EventCD are both repr(C), 16 bytes, align 8, with fields at the same offsets (asserted in
        // buf.rs); every bit pattern of either is valid for the other.
        let ev: &[EventCD] = unsafe { std::slice::from_raw_parts(recs.as_ptr() as *const EventCD, recs.len()) };
        let mut keep = filled(ev.len(), false)?;
        let r = py.detach(|| {
            #[cfg(feature = "test-seams")]
            crate::test_control::checkpoint("filter.snapshot");
            let mut g = self.lock();
            core!(&mut *g, c => c.filter().run(ev, &mut keep))
        });
        r.map_err(fe)?;
        let kept = if collect {
            let mut v = rec_pool().take(0);
            v.try_reserve_exact(keep.iter().filter(|k| **k).count()).map_err(allocation_error)?;
            v.extend(recs.iter().zip(&keep).filter(|(_, k)| **k).map(|(r, _)| *r));
            Some(v)
        } else {
            None
        };
        Ok((keep, kept))
    }
}


#[cfg(all(test, target_os = "linux"))]
mod allocation_tests {
    use super::*;

    #[test]
    #[ignore = "launched by the parent test under a bounded address-space limit"]
    fn allocation_failure_child() {
        Python::initialize();
        Python::attach(|py| {
            for tick in ["u16", "u32", "u64"] {
                let result = PyFilter::new(65535, 65535, None, None, None, tick);
                assert!(matches!(result, Err(ref e) if e.is_instance_of::<pyo3::exceptions::PyMemoryError>(py)),
                    "FILTER_ALLOCATION_MUST_RETURN_MEMORY_ERROR: tick={tick}");
            }
            let small = PyFilter::new(8, 8, None, None, None, "u64");
            assert!(small.is_ok(), "allocation refusal must leave the interpreter usable");
        });
    }

    #[test]
    fn today_filter_allocation_failure_returns_memory_error() {
        let exe = std::env::current_exe().unwrap();
        let output = std::process::Command::new("bash")
            .args(["-c", "ulimit -c 0; ulimit -v 524288; exec \"$1\" --exact filter::allocation_tests::allocation_failure_child --ignored --nocapture", "filter-allocation"])
            .arg(exe).output().unwrap();
        assert!(output.status.success(), "FILTER_ALLOCATION_MUST_RETURN_MEMORY_ERROR: bounded child status={}\n{}\n{}",
            output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    }

}


#[cfg(test)]
mod adaptive_tests {
    use super::*;

    #[test]
    fn today_filter_adaptive_history_rejects_narrowing() {
        Python::initialize();
        Python::attach(|py| {
            for history in [1u32, 16, 0, 17, 255, 256, 257, u32::MAX] {
                let window = PyDict::new(py);
                window.set_item("history", history).unwrap();
                let baf = PyDict::new(py);
                baf.set_item("window", window).unwrap();
                let result = PyFilter::new(8, 8, None, None, Some(baf.as_any()), "u32");
                if (1..=16).contains(&history) {
                    assert!(result.is_ok(), "valid adaptive history refused: {history}");
                } else {
                    assert!(matches!(result, Err(ref e) if e.is_instance_of::<PyValueError>(py)),
                        "ADAPTIVE_HISTORY_MUST_NOT_WRAP: history={history}");
                }
            }
        });
    }
}
