use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::sync::Mutex;
use unievent_show::{Painter, Pol, Theme, SIZE};

fn frames_array<'py>(py: Python<'py>, data: Vec<u8>, n: usize) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, data).reshape([n, SIZE, SIZE, 3])?.into_any())
}

#[pyclass(module = "event_vision_sdk._native", name = "_Painter")]
pub struct PyPainter(Mutex<Painter>);

#[pymethods]
impl PyPainter {
    #[new]
    #[pyo3(signature = (geometry, window_us, period_us, *, afterglow=true, theme="okabe", polarity="both", on=None, off=None, bg=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(geometry: (u16, u16), window_us: i64, period_us: i64, afterglow: bool, theme: &str, polarity: &str, on: Option<&str>, off: Option<&str>, bg: Option<&str>) -> PyResult<Self> {
        let names = || unievent_show::THEMES.iter().map(|t| t.0).collect::<Vec<_>>().join(", ");
        let mut th = Theme::named(theme).ok_or_else(|| PyValueError::new_err(format!("theme must be one of {}, not {theme:?}", names())))?;
        for (slot, value, what) in [(&mut th.on, on, "on"), (&mut th.off, off, "off"), (&mut th.bg, bg, "bg")] {
            if let Some(v) = value {
                *slot = unievent_show::hex(v).ok_or_else(|| PyValueError::new_err(format!("{what} colour must be #RRGGBB, not {v:?}")))?;
            }
        }
        let pol = match polarity {
            "both" => Pol::Both,
            "on" => Pol::On,
            "off" => Pol::Off,
            _ => return Err(PyValueError::new_err(format!("polarity must be both, on or off, not {polarity:?}"))),
        };
        Painter::new(geometry, &th, pol, window_us, period_us, afterglow).map(|p| PyPainter(Mutex::new(p))).map_err(PyValueError::new_err)
    }

    fn feed<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<'py, u16>, y: PyReadonlyArray1<'py, u16>, p: PyReadonlyArray1<'py, u8>, t: PyReadonlyArray1<'py, i64>) -> PyResult<(usize, Vec<i64>, Bound<'py, PyAny>)> {
        let (x, y, p, t) = (x.as_slice()?, y.as_slice()?, p.as_slice()?, t.as_slice()?);
        if [y.len(), p.len(), t.len()].iter().any(|&n| n != x.len()) {
            return Err(PyValueError::new_err("x, y, p and t must have one length"));
        }
        let mut frames = Vec::new();
        let used = self.0.lock().unwrap_or_else(|e| e.into_inner()).feed(x, y, p, t, 1, &mut frames);
        let times = frames.iter().map(|f| f.0).collect();
        let n = frames.len();
        let data: Vec<u8> = frames.into_iter().flat_map(|f| f.1).collect();
        Ok((used, times, frames_array(py, data, n)?))
    }

    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Option<(i64, Bound<'py, PyAny>)>> {
        let f = self.0.lock().unwrap_or_else(|e| e.into_inner()).finish();
        f.map(|(t, d)| Ok((t, frames_array(py, d, 1)?))).transpose()
    }

    #[getter]
    fn out_of_range(&self) -> u64 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).out_of_range()
    }
}

#[pyfunction]
#[pyo3(name = "_png")]
pub fn png<'py>(py: Python<'py>, rgb: PyReadonlyArray3<'py, u8>) -> PyResult<Bound<'py, PyBytes>> {
    let s = rgb.shape();
    if s[2] != 3 {
        return Err(PyValueError::new_err("a frame must be height x width x 3"));
    }
    let data = rgb.as_slice()?;
    let out = unievent_show::png(data, s[1] as u32, s[0] as u32).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

fn info<'py>(py: Python<'py>, s: unievent_open::sources::SourceInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("scheme", s.scheme)?;
    d.set_item("aliases", s.aliases)?;
    d.set_item("live", s.live)?;
    d.set_item("description", s.description)?;
    d.set_item("example", s.example)?;
    d.set_item("origin", s.origin)?;
    d.set_item("available", s.available.is_ok())?;
    d.set_item("why_not", s.available.err())?;
    Ok(d)
}

/// Every scheme `open` accepts, with `available` and, when it is not, `why_not`.
#[pyfunction]
pub fn sources(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let items = unievent_open::sources::sources().into_iter().map(|s| info(py, s)).collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

#[pyfunction]
#[pyo3(name = "_resolve_source")]
pub fn resolve_source<'py>(py: Python<'py>, uri: &str) -> PyResult<Bound<'py, PyDict>> {
    let r = unievent_open::sources::resolve(uri).map_err(|e| crate::read_error(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("scheme", r.scheme)?;
    d.set_item("target", r.target)?;
    d.set_item("live", r.live)?;
    d.set_item("origin", r.origin)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPainter>()?;
    m.add_function(wrap_pyfunction!(png, m)?)?;
    m.add_function(wrap_pyfunction!(sources, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_source, m)?)?;
    Ok(())
}
