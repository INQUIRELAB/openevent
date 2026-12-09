use crate::events::{event_slice, soa_ref, to_events};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::sync::Arc;
use unievent_core::Sink;
use unievent_evt::TimeBase;
use unievent_open::registry::{EventSlice, Format, FormatReader, FormatWriter};
use unievent_open::{OpenError, Opened, Request};

fn open_err(e: OpenError) -> PyErr {
    match e {
        OpenError::Io(e) => PyErr::from(e),
        OpenError::Message(m) => PyValueError::new_err(m),
    }
}

/// The registry's readers and writers: name, role, aliases, extensions, magic bytes and description.
#[pyfunction]
pub fn formats<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    let row = |role: &str, f: &Format, header: Option<bool>| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("name", &f.name)?;
        d.set_item("role", role)?;
        if let Some(h) = header { d.set_item("carries_header", h)?; }
        d.set_item("aliases", f.aliases.clone())?;
        d.set_item("extensions", f.extensions.clone())?;
        d.set_item("magic", f.magic.iter().filter(|m| !m.is_empty()).map(|m| PyBytes::new(py, m)).collect::<Vec<_>>())?;
        d.set_item("description", &f.description)?;
        Ok(d)
    };
    for e in unievent_open::registry::readers() { out.append(row("read", &e.format, None)?)?; }
    for e in unievent_open::registry::writers() { out.append(row("write", &e.format, Some(e.writer.carries_header()))?)?; }
    Ok(out)
}

/// Write events to `path` and return the bytes written; the format comes from `format` or the extension,
/// and `header` pairs go into formats that have a header.
#[pyfunction]
#[pyo3(signature = (path, events, *, format=None, geometry=None, header=None, layout=None))]
pub fn write(py: Python<'_>, path: &str, events: &Bound<'_, PyAny>, format: Option<&str>, geometry: Option<(u16, u16)>, header: Option<&Bound<'_, PyDict>>, layout: Option<&str>) -> PyResult<u64> {
    let mut entry = unievent_open::registry::writer_for_option(format, path, "format=").map_err(open_err)?;
    match layout {
        None | Some("default") => {}
        Some("openeb") if entry.format.name == "hdf5" => entry.writer = unievent_open::hdf5_openeb_writer(),
        Some("openeb") => return Err(PyValueError::new_err(format!("layout='openeb' is an HDF5 layout; this file would be written as {}", entry.format.name))),
        Some(other) => return Err(PyValueError::new_err(format!("unknown layout '{other}' (expected 'default' or 'openeb')"))),
    }
    if events.is_instance_of::<crate::reader::Recording>() || events.is_instance_of::<crate::reader::EventStream>() {
        return write_stream(py, path, events, entry, geometry, header);
    }
    let ev = to_events(py, events, geometry)?;
    let ev = ev.bind(py).get();
    ev.microseconds("writing an event file")?;
    let (piece, g) = (ev.soa_py(py)?, geometry.unwrap_or(ev.geometry));
    let mut pairs: Vec<(String, String)> = match header {
        Some(h) => h.iter().map(|(k, v)| Ok((k.extract::<String>()?, v.str()?.to_string()))).collect::<PyResult<_>>()?,
        None => Vec::new(),
    };
    if !pairs.is_empty() && !entry.writer.carries_header() {
        return Err(PyValueError::new_err(format!("a {} file has no room for header pairs", entry.format.name)));
    }
    if entry.writer.carries_header() && !pairs.iter().any(|(k, _)| k == crate::ledger::CHAIN_KEY) {
        if let Some(chain) = ev.loss_chain()? {
            pairs.push((crate::ledger::CHAIN_KEY.to_string(), chain));
        }
    }
    let out = path.to_string();
    py.detach(move || {
        let (output, file) = crate::atomic::AtomicOutput::new(&out)?;
        drop(file);
        let tmp = output.temporary().to_str().ok_or("the output path is not valid text")?.to_string();
        let r = soa_ref(&piece);
        let bytes = entry.writer.write(&tmp, &event_slice(&r, g), &pairs)?;
        output.commit(std::fs::OpenOptions::new().write(true).open(&tmp)?)?;
        Ok::<u64, OpenError>(bytes)
    }).map_err(open_err)
}

fn write_stream(py: Python<'_>, path: &str, source: &Bound<'_, PyAny>, entry: unievent_open::registry::WriterEntry, geometry: Option<(u16, u16)>, header: Option<&Bound<'_, PyDict>>) -> PyResult<u64> {
    let pairs: Vec<(String, String)> = match header {
        Some(h) => h.iter().map(|(k, v)| Ok((k.extract::<String>()?, v.str()?.to_string()))).collect::<PyResult<_>>()?,
        None => Vec::new(),
    };
    if !pairs.is_empty() && !entry.writer.carries_header() {
        return Err(PyValueError::new_err(format!("a {} file has no room for header pairs", entry.format.name)));
    }
    let batches = if source.is_instance_of::<crate::reader::Recording>() {
        let kw = PyDict::new(py);
        kw.set_item("n_events", 1usize << 20)?;
        kw.set_item("layout", "soa")?;
        source.call_method("stream", (), Some(&kw))?
    } else {
        source.clone()
    };
    let g = match geometry { Some(g) => g, None => batches.getattr("geometry")?.extract::<(u16, u16)>()? };
    let (output, file) = crate::atomic::AtomicOutput::new(path)?;
    drop(file);
    let tmp = output.temporary().to_str().ok_or_else(|| PyValueError::new_err("the output path is not valid text"))?.to_string();
    let name = entry.format.name.clone();
    let mut w = py.detach(|| entry.writer.stream(&tmp, unievent_core::Geometry::new(g.0, g.1), &pairs)).map_err(open_err)?
        .ok_or_else(|| PyValueError::new_err(format!("a {name} file cannot be written from a stream; write ue.read(source) instead")))?;
    for item in batches.try_iter()? {
        let ev = to_events(py, &item?, Some(g))?;
        let ev = ev.bind(py).get();
        ev.microseconds("writing an event file")?;
        let piece = ev.soa_py(py)?;
        py.detach(|| w.push(&event_slice(&soa_ref(&piece), g))).map_err(open_err)?;
    }
    py.detach(move || {
        let bytes = w.finish()?;
        output.commit(std::fs::OpenOptions::new().write(true).open(&tmp)?)?;
        Ok::<u64, OpenError>(bytes)
    }).map_err(open_err)
}

fn strings(v: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    match v {
        None => Ok(Vec::new()),
        Some(v) if v.is_instance_of::<pyo3::types::PyString>() => Ok(vec![v.extract()?]),
        Some(v) => v.try_iter()?.map(|s| s?.extract::<String>()).collect(),
    }
}

fn column(py: Python<'_>, d: &Bound<'_, PyAny>, key: &str) -> PyResult<Vec<i64>> {
    let np = py.import("numpy")?;
    let a = d.get_item(key).map_err(|_| PyValueError::new_err(format!("a format plug-in's read() must return a mapping with x, y, p and t; '{key}' is missing")))?;
    let a = np.call_method1("asarray", (a,))?;
    if !a.getattr("dtype")?.getattr("kind")?.extract::<String>()?.chars().all(|k| "iub".contains(k)) {
        return Err(PyTypeError::new_err(format!("plug-in column '{key}' must hold integers")));
    }
    let b = np.call_method1("ascontiguousarray", (a, "<i8"))?.call_method0("tobytes")?;
    Ok(b.cast::<PyBytes>()?.as_bytes().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

struct PyPlugin {
    name: String,
    read: Option<Py<PyAny>>,
    write: Option<Py<PyAny>>,
}

impl FormatReader for PyPlugin {
    fn decode(&self, path: &str, req: &Request, _: TimeBase, sink: &mut dyn Sink) -> Result<Opened, OpenError> {
        Python::attach(|py| -> PyResult<Opened> {
            let read = self.read.as_ref().ok_or_else(|| PyValueError::new_err(format!("format '{}' registered no reader", self.name)))?;
            let r = read.bind(py).call1((path,))?;
            let [x, y, p, t] = ["x", "y", "p", "t"].map(|k| column(py, &r, k));
            let (x, y, p, t) = (x?, y?, p?, t?);
            if [y.len(), p.len(), t.len()].iter().any(|&n| n != x.len()) {
                return Err(PyValueError::new_err("plug-in columns x, y, p and t must have one length"));
            }
            let dim = |k: &str| -> PyResult<Option<u16>> { r.get_item(k).ok().map(|v| v.extract::<u16>()).transpose() };
            let stored = match (dim("width")?, dim("height")?) { (Some(w), Some(h)) => Some((w, h)), _ => None };
            let g = match (stored, req.geometry) {
                (Some(s), Some(a)) if s != a => return Err(PyValueError::new_err(format!("caller geometry {a:?} disagrees with the plug-in's {s:?}"))),
                (Some(g), _) | (None, Some(g)) => g,
                (None, None) => return Err(PyValueError::new_err(format!("format '{}' returned no width and height; pass geometry=(width,height)", self.name))),
            };
            let header: Vec<(String, String)> = match r.get_item("header") {
                Ok(h) if !h.is_none() => h.cast::<PyDict>()?.iter().map(|(k, v)| Ok((k.extract::<String>()?, v.str()?.to_string()))).collect::<PyResult<_>>()?,
                _ => Vec::new(),
            };
            let format = match r.get_item("format") { Ok(f) if !f.is_none() => f.extract::<String>()?, _ => self.name.clone() };
            unievent_open::registry::deliver(path, &format, g, header, &x, &y, &p, &t, sink).map_err(|e| PyValueError::new_err(e.to_string()))
        }).map_err(|e| OpenError::Message(format!("format plug-in '{}': {e}", self.name)))
    }
}

impl FormatWriter for PyPlugin {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        Python::attach(|py| -> PyResult<u64> {
            let write = self.write.as_ref().ok_or_else(|| PyValueError::new_err(format!("format '{}' registered no writer", self.name)))?;
            let np = py.import("numpy")?;
            let col = |bytes: Vec<u8>, dtype: &str| np.call_method1("frombuffer", (PyBytes::new(py, &bytes), dtype));
            let d = PyDict::new(py);
            d.set_item("x", col(ev.x.iter().flat_map(|v| v.to_le_bytes()).collect(), "<u2")?)?;
            d.set_item("y", col(ev.y.iter().flat_map(|v| v.to_le_bytes()).collect(), "<u2")?)?;
            d.set_item("p", col(ev.p.to_vec(), "u1")?)?;
            d.set_item("t", col(ev.t.iter().flat_map(|v| v.to_le_bytes()).collect(), "<i8")?)?;
            d.set_item("width", ev.geometry.width)?;
            d.set_item("height", ev.geometry.height)?;
            let h = PyDict::new(py);
            for (k, v) in header { h.set_item(k, v)?; }
            let r = write.bind(py).call1((path, d, h))?;
            Ok(if r.is_none() { 0 } else { r.extract()? })
        }).map_err(|e| OpenError::Message(format!("format plug-in '{}': {e}", self.name)))
    }
}

/// Register a Python reader and/or writer under `name`, with optional `magic`, `extensions`, `aliases` and `description`.
/// `read(path)` returns `x, y, p, t`; `write(path, events, header)` receives the columns.
#[pyfunction]
#[pyo3(signature = (name, *, read=None, write=None, magic=None, extensions=None, aliases=None, description=""))]
#[allow(clippy::too_many_arguments)]
pub fn register_format(name: &str, read: Option<Py<PyAny>>, write: Option<Py<PyAny>>, magic: Option<&Bound<'_, PyAny>>, extensions: Option<&Bound<'_, PyAny>>, aliases: Option<&Bound<'_, PyAny>>, description: &str) -> PyResult<()> {
    if read.is_none() && write.is_none() { return Err(PyValueError::new_err("register_format needs read, write or both")); }
    let magic: Vec<Vec<u8>> = match magic {
        None => Vec::new(),
        Some(m) if m.is_instance_of::<PyBytes>() => vec![m.extract()?],
        Some(m) => m.try_iter()?.map(|b| b?.extract::<Vec<u8>>()).collect::<PyResult<_>>()?,
    };
    let mut format = Format::new(name);
    format.aliases = strings(aliases)?.iter().map(|s| s.to_ascii_lowercase()).collect();
    format.extensions = strings(extensions)?.iter().map(|s| s.trim_start_matches('.').to_ascii_lowercase()).collect();
    format.magic = magic;
    format.description = description.to_string();
    let (has_read, has_write) = (read.is_some(), write.is_some());
    let plugin = Arc::new(PyPlugin { name: format.name.clone(), read, write });
    if has_read { unievent_open::register_reader(format.clone(), plugin.clone()).map_err(open_err)?; }
    if has_write { unievent_open::register_writer(format, plugin).map_err(open_err)?; }
    Ok(())
}
