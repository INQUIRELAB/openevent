use crate::events::{event_slice, soa_ref, Events};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use unievent_open::{cert, OpenError};

fn open_err(e: OpenError) -> PyErr {
    match e {
        OpenError::Io(e) => PyOSError::new_err(e.to_string()),
        OpenError::Message(m) => PyValueError::new_err(m),
    }
}

fn read_base(py: Python<'_>, path: &str, time_base: &str) -> PyResult<Events> {
    crate::reader::read_path(py, path, "soa", 0, None, None, time_base, 262_144, "point_in_time", None, None, None, None, None, None, None, crate::archive::CACHE_BYTES, false)
}

fn first_times(py: Python<'_>, path: &str) -> PyResult<Vec<i64>> {
    let ev = read_base(py, path, "first")?;
    let piece = ev.soa()?;
    let r = soa_ref(&piece);
    Ok(event_slice(&r, ev.geometry).t.to_vec())
}

fn declared(path: &str, ev: &Events) -> cert::Declared {
    let format = unievent_open::detect(path, None).map_or("unknown", |k| k.name()).to_string();
    cert::Declared { format, geometry: Some(ev.geometry), time_unit: if ev.ns { "ns" } else { "us" }.to_string() }
}

#[pyfunction]
#[pyo3(name = "_seal", signature = (path, window_us))]
pub fn seal(py: Python<'_>, path: &str, window_us: u64) -> PyResult<String> {
    let first = first_times(py, path)?;
    let ev = read_base(py, path, "absolute")?;
    let piece = ev.soa()?;
    let r = soa_ref(&piece);
    let s = event_slice(&r, ev.geometry);
    let d = declared(path, &ev);
    let out = py.detach(|| -> Result<cert::Seal, OpenError> { cert::seal_events(&s, &first, window_us, cert::file_identity(path)?, d) }).map_err(open_err)?;
    Ok(out.to_json().to_string())
}

#[pyfunction]
#[pyo3(name = "_certify", signature = (path, seal=None, window_us=None, time_base="first"))]
pub fn certify(py: Python<'_>, path: &str, seal: Option<&str>, window_us: Option<u64>, time_base: &str) -> PyResult<String> {
    if time_base != "first" && time_base != "absolute" {
        return Err(PyValueError::new_err(format!("time_base must be 'first' or 'absolute', got {time_base:?}")));
    }
    let sealed = seal.map(cert::Seal::from_json).transpose().map_err(open_err)?;
    if let (Some(s), Some(w)) = (&sealed, window_us) {
        if s.window_us != w {
            return Err(PyValueError::new_err(format!("window_us={w} disagrees with the seal's {} us windows; leave window_us out to use the seal's", s.window_us)));
        }
    }
    let first = if sealed.is_some() && time_base == "first" { Some(first_times(py, path)?) } else { None };
    let ev = read_base(py, path, "absolute")?;
    let piece = ev.soa()?;
    let r = soa_ref(&piece);
    let s = event_slice(&r, ev.geometry);
    let ledger = ev.ledger.as_ref();
    let d = declared(path, &ev);
    let c = py
        .detach(|| match &sealed {
            Some(seal) => cert::certify_seal(&s, first.as_deref(), seal, Some(&cert::file_identity(path)?), &d),
            None => cert::certify_ledger(&s, ledger, window_us.unwrap_or(cert::WINDOW_US)),
        })
        .map_err(open_err)?;
    Ok(c.to_json().to_string())
}
