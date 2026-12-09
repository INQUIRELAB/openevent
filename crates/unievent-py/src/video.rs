use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature = (source, out, params=None, credits=1024))]
pub fn _simulate<'py>(py: Python<'py>, source: &str, out: &str, params: Option<&str>, credits: usize) -> PyResult<Bound<'py, PyDict>> {
    let (path, mut o) = unievent_backend_video::parse_source(source).map_err(PyValueError::new_err)?;
    if let Some(list) = params {
        o.apply(list).map_err(PyValueError::new_err)?;
    }
    if credits == 0 {
        return Err(PyValueError::new_err("credits must be positive"));
    }
    let out_path = std::path::PathBuf::from(out);
    let c = py.detach(move || unievent_backend_video::capture::capture(&path, o, Some(&out_path), None, credits)).map_err(crate::reader::read_err)?;
    let d = PyDict::new(py);
    d.set_item("source", &c.source)?;
    d.set_item("simulator", &c.simulator)?;
    d.set_item("width", c.width)?;
    d.set_item("height", c.height)?;
    d.set_item("events", c.events)?;
    d.set_item("on", c.on)?;
    d.set_item("off", c.off)?;
    d.set_item("packets", c.packets)?;
    d.set_item("source_lost_packets", c.source_lost)?;
    d.set_item("storage_lost_packets", c.storage_lost)?;
    d.set_item("lane_lost", c.lost)?;
    d.set_item("declared_frames", c.declared_frames)?;
    d.set_item("decoded_frames", c.decoded_frames)?;
    d.set_item("frame_count_check", c.frame_count_check.clone())?;
    d.set_item("frame_times", c.frame_times.clone())?;
    d.set_item("decoder_messages", c.decoder_messages.clone())?;
    d.set_item("decode_damage", c.decode_damage.clone())?;
    d.set_item("published", c.published)?;
    d.set_item("backward_steps", c.backward_steps)?;
    d.set_item("ended", c.ended.as_deref())?;
    d.set_item("tail", &c.tail)?;
    d.set_item("clean", c.clean)?;
    d.set_item("ledger", c.ledger.to_json())?;
    Ok(d)
}
