//! Writers, the XDC1 column coding and in-memory decoding: `write_raw`, `write_dat`, `encode`, `decode`,
//! `xdc1_encode`, `xdc1_decode`.

use crate::buf::{Layout, Piece};
use crate::events::{event_slice, soa_ref, to_events, Events};
use crate::reader::{parse_time_base, read_err};
use crate::sinks::{AosOut, OutSink, SoaOut};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::borrow::Cow;
use std::time::{SystemTime, UNIX_EPOCH};
use unievent_core::Geometry;
use unievent_evidence::LossLedger;
use crate::interruptible_encode::{encode_evt2, encode_evt21, encode_evt3};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, WordOrder};
use crate::writer_io::write_dat as rust_write_dat;
use crate::writer_io::write_raw as rust_write_raw;
use unievent_raw::{FormatSpec, RawError};

fn format_of(s: &str) -> PyResult<EvtFormat> {
    match s.to_ascii_lowercase().as_str() {
        "evt2" | "evt20" | "2.0" => Ok(EvtFormat::Evt2),
        "evt21" | "2.1" => Ok(EvtFormat::Evt21),
        "evt3" | "3.0" => Ok(EvtFormat::Evt3),
        o => Err(PyValueError::new_err(format!("format must be 'evt2', 'evt21' or 'evt3', not '{o}'"))),
    }
}

/// An event the format cannot hold is the caller's argument; anything else is an I/O failure.
fn write_err(e: RawError, path: &str) -> PyErr {
    match e {
        RawError::Encode(x) => PyValueError::new_err(format!("encode: {x:?}")),
        RawError::Io(error) => crate::write_io_error(error, path),
        o => crate::write_error(o),
    }
}

fn order_of(s: &str) -> PyResult<WordOrder> {
    match s {
        "native" | "little" => Ok(WordOrder::Native),
        "legacy" => Ok(WordOrder::Legacy),
        o => Err(PyValueError::new_err(format!("word_order must be 'native' or 'legacy', not '{o}'"))),
    }
}

/// The SoA piece of anything that holds events, its geometry and the loss chain a writer persists.
fn soa_of(py: Python<'_>, events: &Bound<'_, PyAny>, geometry: Option<(u16, u16)>) -> PyResult<(Piece, (u16, u16), Option<String>)> {
    let ev = to_events(py, events, geometry)?;
    let ev = ev.bind(py).get();
    ev.microseconds("writing an event file")?;
    Ok((ev.soa_py(py)?, geometry.unwrap_or(ev.geometry), ev.loss_chain()?))
}

/// Writes a Prophesee RAW file: header (`evt`, `format`, `geometry`, `input_loss_ledger` when the events carry loss, plus `header` fields) and the events encoded
/// in `format` (`"evt21"` default, `"evt2"`, `"evt3"`). Reads back event for event through `open`. `events` is an
/// `Events`, a structured array or an `(x, y, p, t)` tuple (give `geometry` for bare columns). Coordinates of 2048
/// or more are refused (the formats' 11-bit address fields). Column events are encoded in place. Returns the
/// payload size in bytes.
#[pyfunction]
#[pyo3(signature = (path, events, *, format="evt21", geometry=None, word_order="native", header=None))]
pub fn write_raw(py: Python<'_>, path: &str, events: &Bound<'_, PyAny>, format: &str, geometry: Option<(u16, u16)>, word_order: &str, header: Option<&Bound<'_, PyDict>>) -> PyResult<u64> {
    let fmt = format_of(format)?;
    let order = order_of(word_order)?;
    let (piece, g, chain) = soa_of(py, events, geometry)?;
    let mut extra: Vec<(String, String)> = match header {
        Some(h) => h.iter().map(|(k, v)| Ok((k.extract::<String>()?, v.str()?.to_string()))).collect::<PyResult<_>>()?,
        None => Vec::new(),
    };
    if let Some(c) = chain.filter(|_| !extra.iter().any(|(k, _)| k == crate::ledger::CHAIN_KEY)) {
        extra.push((crate::ledger::CHAIN_KEY.to_string(), c));
    }
    if extra.iter().any(|(key, _)| ["evt", "format", "geometry", "endianness"].iter().any(|reserved| key.eq_ignore_ascii_case(reserved))) {
        return Err(PyValueError::new_err("header must not override reserved evt, format, geometry or endianness fields"));
    }
    let out = path.to_string();
    py.detach(move || crate::signals::run(|| {
        let r = soa_ref(&piece);
        let slice = event_slice(&r, g);
        let spec = FormatSpec { format: fmt, geometry: Some(Geometry::new(g.0, g.1)), word_order: order };
        let ex: Vec<(&str, &str)> = extra.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        rust_write_raw(&out, &spec, &slice, &ex)
    }))?
    .map_err(|error| write_err(error, path))
}

fn utc_date() -> String {
    let s = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rem) = (s / 86400, s % 86400);
    let z = days as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Writes a legacy `.dat` file (Version 2, CD events). Times must lie in 0..2^32 us and
/// coordinates must fit 14 bits. Returns the payload size in bytes.
#[pyfunction]
#[pyo3(signature = (path, events, *, date=None, geometry=None))]
pub fn write_dat(py: Python<'_>, path: &str, events: &Bound<'_, PyAny>, date: Option<&str>, geometry: Option<(u16, u16)>) -> PyResult<u64> {
    let (piece, g, chain) = soa_of(py, events, geometry)?;
    let date = date.map(str::to_string).unwrap_or_else(utc_date);
    let (out, date) = (path.to_string(), match chain { Some(c) => format!("{date}
% {} {c}", crate::ledger::CHAIN_KEY), None => date });
    py.detach(move || crate::signals::run(|| {
        let r = soa_ref(&piece);
        rust_write_dat(&out, &event_slice(&r, g), &date)
    }))?
    .map_err(|error| write_err(error, path))
}

/// The bytes of `events` encoded as an EVT stream (no file header): the payload `write_raw` writes after its leading
/// TIME_HIGH 0 word, which it adds when the first event is past the first TIME_HIGH unit.
#[pyfunction]
#[pyo3(signature = (events, *, format="evt21", word_order="native", geometry=None))]
pub fn encode<'py>(py: Python<'py>, events: &Bound<'py, PyAny>, format: &str, word_order: &str, geometry: Option<(u16, u16)>) -> PyResult<Bound<'py, PyBytes>> {
    let fmt = format_of(format)?;
    let order = order_of(word_order)?;
    let (piece, g, _) = soa_of(py, events, geometry)?;
    let out = py
        .detach(|| crate::signals::run(|| {
            let r = soa_ref(&piece);
            let s = event_slice(&r, g);
            match fmt {
                EvtFormat::Evt2 => encode_evt2(&s),
                EvtFormat::Evt21 => encode_evt21(&s, order),
                EvtFormat::Evt3 => encode_evt3(&s),
            }
        }))?
        .map_err(|e| PyValueError::new_err(format!("encode: {e:?}")))?;
    Ok(PyBytes::new(py, &out))
}

fn bytes_of<'a, 'py>(obj: &'a Bound<'py, PyAny>) -> PyResult<Cow<'a, [u8]>> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(Cow::Borrowed(b.as_bytes()));
    }
    let b = obj.py().get_type::<PyBytes>().call1((obj,)).map_err(|_| PyTypeError::new_err("expected bytes or a bytes-like object"))?;
    let b = b.cast::<PyBytes>().map_err(|_| PyTypeError::new_err("expected bytes or a bytes-like object"))?;
    Ok(Cow::Owned(b.as_bytes().to_vec()))
}

/// Decodes an EVT byte string held in memory (the payload of a RAW file, a capture buffer): `format` is `"evt2"`,
/// `"evt21"` or `"evt3"`. The decoder takes the bytes whole, so a word split by the caller's own chunking is not
/// possible here; use `Recording` for files. Returns `Events` with their `.ledger`.
#[pyfunction]
#[pyo3(signature = (data, *, format, geometry=None, time_base="first", word_order="native", layout="aos"))]
pub fn decode(py: Python<'_>, data: &Bound<'_, PyAny>, format: &str, geometry: Option<(u16, u16)>, time_base: &str, word_order: &str, layout: &str) -> PyResult<Events> {
    let fmt = format_of(format)?;
    let order = order_of(word_order)?;
    let tb = parse_time_base(time_base)?;
    let layout = Layout::parse(layout).map_err(PyValueError::new_err)?;
    let bytes = bytes_of(data)?;
    let g = geometry.unwrap_or((2048, 2048));
    let run = |bytes: &[u8]| -> (crate::buf::ChunkData, LossLedger) {
        fn go<O: OutSink>(bytes: &[u8], fmt: EvtFormat, g: (u16, u16), order: WordOrder, tb: unievent_evt::TimeBase) -> (crate::buf::ChunkData, LossLedger) {
            let mut dec = AnyDecoder::new(fmt, Some(Geometry::new(g.0, g.1)), order, tb);
            let mut out = O::create(g, bytes.len() / 2 + 1024);
            for block in bytes.chunks(65_536) {
                crate::signals::checkpoint();
                dec.decode(block, &mut out);
            }
            dec.finish(&mut out);
            let mut l = LossLedger::new();
            l.add_decoder(dec.counters(), fmt == EvtFormat::Evt3);
            (out.take(0), l)
        }
        match layout {
            Layout::Aos => go::<AosOut>(bytes, fmt, g, order, tb),
            Layout::Soa => go::<SoaOut>(bytes, fmt, g, order, tb),
        }
    };
    let (chunk, ledger) = py.detach(|| crate::signals::run(|| run(&bytes)))?;
    Ok(Events::from_chunk(chunk, Some(ledger)))
}

/// XDC1: the archive's exact column coding of EVT 2.1 words, lossless on any byte string. `lead` is the number of
/// bytes before the first whole 64-bit word (the packet's source offset modulo 8, see the archive format);
/// `stored=True` keeps the bytes raw; `level` is the zstd level of the columns.
#[pyfunction]
#[pyo3(signature = (payload, *, lead=0, stored=false, level=3))]
pub fn xdc1_encode<'py>(py: Python<'py>, payload: &Bound<'py, PyAny>, lead: usize, stored: bool, level: i32) -> PyResult<Bound<'py, PyBytes>> {
    let b = bytes_of(payload)?;
    if lead > b.len() || lead > 7 {
        return Err(PyValueError::new_err("lead is the 0 to 7 bytes before the first whole word, and at most the payload length"));
    }
    let out = py.detach(|| unievent_codec::encode(&b, lead, stored, level));
    Ok(PyBytes::new(py, &out))
}

/// The inverse of `xdc1_encode`: `payload_len` is the original payload's length in bytes.
#[pyfunction]
#[pyo3(signature = (body, payload_len, *, stored=false))]
pub fn xdc1_decode<'py>(py: Python<'py>, body: &Bound<'py, PyAny>, payload_len: usize, stored: bool) -> PyResult<Bound<'py, PyBytes>> {
    let b = bytes_of(body)?;
    let out = py.detach(|| unievent_codec::decode(&b, payload_len, stored)).map_err(|e| read_err(format!("xdc1: {e}")))?;
    Ok(PyBytes::new(py, &out))
}

