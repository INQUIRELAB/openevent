//! `open`, `Recording` and `EventStream`: the reading side of the package.

use crate::archive;
use crate::arrow;
use crate::buf::{ChunkData, Layout, Piece};
use crate::events::{aos_view, to_soa, Events};
use crate::ledger::PyLedger;
use crate::sinks::{AosOut, OutSink, SoaOut, Trig};
use crate::slicer::{Plan, Slice, Slicer};
use crate::source::{ChunkSource, DatSrc, Hdf5Src, RawSrc, Worker};
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyList};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use unievent_aedat::Aedat4Reader;
use unievent_evidence::LossLedger;
use unievent_evt::TimeBase;
use crate::hdf5_io::Hdf5Reader;
use unievent_raw::dat::{DatKind, DatReader};
use unievent_raw::RawReader;

pub fn read_err(e: impl std::fmt::Display) -> PyErr {
    crate::read_error(e)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Raw,
    Dat,
    Aedat4,
    Hdf5,
    Mcap,
    Dataset,
}

impl Kind {
    fn parse(s: &str) -> Result<Kind, String> {
        match s.to_ascii_lowercase().as_str() {
            "raw" | "evt" | "evt2" | "evt21" | "evt3" => Ok(Kind::Raw),
            "dat" => Ok(Kind::Dat),
            "aedat4" | "aedat" => Ok(Kind::Aedat4),
            "hdf5" | "h5" | "ecf" => Ok(Kind::Hdf5),
            "mcap" | "archive" => Ok(Kind::Mcap),
            o => Err(format!("format must be raw, dat, aedat4, hdf5 or mcap, not '{o}'")),
        }
    }
}

pub struct Info {
    pub kind: Kind,
    pub format: String,
    pub geometry: Option<(u16, u16)>,
    pub header: Vec<(String, String)>,
    pub file_size: u64,
    pub streams: Vec<(String, String, Option<(u16, u16)>)>,
    pub stream: Option<String>,
    pub aedat: Option<Arc<unievent_aedat::Aedat4Index>>,
    pub archive: Option<archive::Probed>,
}

pub fn sniff(path: &str) -> Result<Kind, String> {
    Ok(kind_of(unievent_open::detect(path, None).map_err(|e| crate::dataset_io::opener_error(e, path))?))
}

pub fn kind_of(k: unievent_open::Kind) -> Kind {
    use unievent_open::Kind as K;
    match k {
        K::Raw => Kind::Raw,
        K::Dat => Kind::Dat,
        K::Aedat4 => Kind::Aedat4,
        K::Hdf5 => Kind::Hdf5,
        K::Mcap => Kind::Mcap,
        K::Dataset | K::Registered => Kind::Dataset,
    }
}

pub fn parse_time_base(s: &str) -> PyResult<TimeBase> {
    match s {
        "first" | "first_time_high" => Ok(TimeBase::FirstTimeHigh),
        "absolute" | "sensor" => Ok(TimeBase::Absolute),
        o => Err(PyValueError::new_err(format!("time_base must be 'first' or 'absolute', not '{o}'"))),
    }
}

fn tb_name(t: TimeBase) -> &'static str {
    match t {
        TimeBase::FirstTimeHigh => "first",
        TimeBase::Absolute => "absolute",
    }
}

pub fn probe(path: &str, kind: Kind, stream: Option<&str>, tb: TimeBase, chunk_bytes: usize, mode: &str, cache: u64, assume: &unievent_raw::Assume) -> Result<Info, String> {
    let file_size = std::fs::metadata(path).map_err(|e| crate::io_message(e, path))?.len();
    let mut info = Info { kind, format: String::new(), geometry: None, header: Vec::new(), file_size, streams: Vec::new(), stream: None, aedat: None, archive: None };
    match kind {
        Kind::Raw => {
            let rd = RawReader::open_assuming(path, tb, assume).map_err(|e| crate::io_message(e, path))?.with_chunk_size(chunk_bytes);
            info.format = rd.spec.format.header_name().into();
            info.geometry = rd.spec.geometry.map(|g| (g.width, g.height));
            info.header = rd.header.fields.clone();
            info.header.extend(rd.header.caller_fields(assume));
        }
        Kind::Dat => {
            let rd = DatReader::open(path).map_err(|e| crate::io_message(e, path))?;
            info.format = "DAT".into();
            info.geometry = rd.geometry.map(|g| (g.width, g.height));
            info.header = rd.header.fields.clone();
            if rd.kind == DatKind::Trigger {
                info.header.push(("event_vision_sdk.note".into(), "trigger file: no CD events".into()));
            }
        }
        Kind::Aedat4 => {
            let rd = Aedat4Reader::open(path).map_err(|e| crate::io_message(e, path))?;
            refuse_cut_aedat(&rd, mode == "strict", path)?;
            info.format = "AEDAT4".into();
            info.streams = rd.streams.iter().map(|s| (s.name.clone(), s.type_id.clone(), s.size.map(|g| (g.width, g.height)))).collect();
            let s = rd.event_stream(stream).map_err(|e| crate::io_message(e, path))?;
            info.geometry = s.size.map(|g| (g.width, g.height));
            info.stream = Some(s.name.clone());
            info.header = vec![("compression".into(), format!("{:?}", rd.compression)), ("data_table_position".into(), rd.data_table_position.to_string())];
            info.header.extend(unievent_open::aedat4_header(&rd.info_xml));
            info.aedat = rd.index().map(Arc::new);
        }
        Kind::Hdf5 => {
            let rd = Hdf5Reader::open(path).map_err(|e| crate::io_message(e, path))?;
            if let (Some((size, eof)), true) = (rd.cut(), mode == "strict") {
                return Err(format!("{path}: corrupt HDF5: truncated: the file holds {size} of the {eof} bytes its superblock declares (archive_mode=\"strict\")"));
            }
            info.format = "HDF5".into();
            info.geometry = rd.geometry.map(|g| (g.width, g.height));
            info.header = rd.attrs.clone();
            info.header.push(("events".into(), rd.len().to_string()));
        }
        Kind::Mcap => {
            archive::probe_info(path, &mut info, mode, cache)?;
        }
        Kind::Dataset => return crate::dataset_io::probe(path, mode).map(|(info, _)| info),
    }
    Ok(info)
}

/// What a source opens with.
#[derive(Clone)]
pub struct Opening {
    pub path: String,
    pub kind: Kind,
    pub stream: Option<String>,
    pub tb: TimeBase,
    pub chunk_bytes: usize,
    pub geometry: (u16, u16),
    /// How an archive judges damage: `strict`, `point_in_time` or `salvage`.
    pub mode: String,
    pub count_slice: Option<usize>,
    /// A dataset decode made while opening, handed to the first source instead of decoding again.
    pub decoded: Option<Arc<Mutex<Option<unievent_datasets::Recording>>>>,
    /// Timestamps are nanoseconds (`timestamp_unit="ns"`).
    pub ns: bool,
    pub aedat: Option<Arc<unievent_aedat::Aedat4Index>>,
    pub archive: Option<archive::Probed>,
    /// What the caller states about a RAW file whose header lacks it.
    pub assume: unievent_raw::Assume,
}

fn make<O: OutSink>(o: &Opening, prefetch: usize, cut: Option<&unievent_raw::index::Cut>) -> Result<Box<dyn ChunkSource>, String> {
    let g = o.geometry;
    let src: Box<dyn ChunkSource> = match o.kind {
        Kind::Raw => {
            let mut rd = RawReader::open_assuming(&o.path, o.tb, &o.assume).map_err(|e| crate::io_message(e, &o.path))?.with_chunk_size(o.chunk_bytes);
            if let Some(c) = cut {
                rd = rd.seek_to(c).map_err(|e| crate::io_message(e, &o.path))?;
            }
            Box::new(RawSrc::<O>::new(rd, g, o.count_slice))
        }
        Kind::Dat => {
            let rd = DatReader::open(&o.path).map_err(|e| crate::io_message(e, &o.path))?.with_chunk_size(o.chunk_bytes);
            Box::new(DatSrc::<O>::new(rd, g))
        }
        Kind::Aedat4 => {
            let s = crate::source::AedatSrc::<O>::open(&o.path, o.stream.as_deref(), g, o.aedat.as_deref())?;
            Box::new(match o.count_slice {
                Some(n) => s.with_batch_target(n),
                None => s.with_byte_target(o.chunk_bytes),
            })
        }
        Kind::Hdf5 => Box::new(Hdf5Src::<O>::new(o.path.clone(), g)),
        Kind::Mcap => archive::source::<O>(&o.path, g, o.tb, &o.mode, o.archive.as_ref())?,
        Kind::Dataset => Box::new(crate::dataset_io::DatasetSrc::<O>::open(&o.path, &o.mode, o.decoded.as_deref())?),
    };
    #[cfg(feature = "test-seams")]
    let src: Box<dyn ChunkSource> = match std::env::var("EVENT_VISION_SDK_TEST_PACE_US").ok().map(|v| v.split(',').filter_map(|x| x.parse::<u64>().ok()).collect::<Vec<_>>()) {
        Some(p) if !p.is_empty() => Box::new(crate::source::Paced(src, p, 0)),
        _ => src,
    };
    let k = crate::slab::per()?;
    if prefetch == 0 && k > 0 && O::layout() == Layout::Aos && matches!(o.kind, Kind::Raw | Kind::Dat) {
        return Ok(Box::new(crate::source::SlabSrc::new(src, k)));
    }
    Ok(if prefetch > 0 && !matches!(o.kind, Kind::Hdf5) { Box::new(Worker::prefetch(src, prefetch)?) } else { src })
}

pub fn make_source(o: &Opening, layout: Layout, prefetch: usize) -> Result<Box<dyn ChunkSource>, String> {
    make_source_at(o, layout, prefetch, None)
}

fn make_source_at(o: &Opening, layout: Layout, prefetch: usize, cut: Option<&unievent_raw::index::Cut>) -> Result<Box<dyn ChunkSource>, String> {
    let source = match layout {
        Layout::Aos => make::<AosOut>(o, prefetch, cut),
        Layout::Soa => make::<SoaOut>(o, prefetch, cut),
    }.map_err(|error| crate::io_error::with_filename(error, &o.path))?;
    Ok(Box::new(crate::path_source::PathSource::new(source, o.path.clone())))
}

fn state_index(o: &Opening) -> Option<unievent_raw::index::Evt3Index> {
    if o.kind != Kind::Raw || o.ns || !o.assume.is_empty() {
        return None;
    }
    unievent_raw::index::Evt3Index::load(&o.path, o.tb)
}

/// HDF5 streams retain eager worker startup, including cancellation before the first pull.
pub(crate) fn make_stream_source(o: &Opening, layout: Layout, prefetch: usize) -> Result<Box<dyn ChunkSource>, String> {
    if o.kind != Kind::Hdf5 { return make_source(o, layout, prefetch); }
    let source: Box<dyn ChunkSource> = match layout {
        Layout::Aos => Box::new(Hdf5Src::<AosOut>::new(o.path.clone(), o.geometry).into_stream()?),
        Layout::Soa => Box::new(Hdf5Src::<SoaOut>::new(o.path.clone(), o.geometry).into_stream()?),
    };
    Ok(Box::new(crate::path_source::PathSource::new(source, o.path.clone())))
}

// ---- Recording ----

/// A file opened for reading: its format, geometry and header are known; nothing is decoded until you ask.
/// `stream(...)` iterates, `read()` returns everything. Each call opens the file afresh, so a recording can be read
/// again and from several threads.
#[pyclass(frozen, module = "event_vision_sdk", name = "Recording")]
pub struct Recording {
    pub(crate) open: Opening,
    pub(crate) info: Info,
    pub(crate) last: Arc<Mutex<Option<LossLedger>>>,
}

/// Open a recording, sniffing RAW, DAT, AEDAT4, HDF5/ECF or MCAP content unless `format` is given.
/// Only metadata is inspected; `stream()` decodes read-only NumPy views without copying except when a slice
/// spans chunks. `time_base="first"` subtracts the first RAW TIME_HIGH; "absolute" retains sensor time.
/// An archive's open keeps its bytes and recovery for the first stream or read only while they fit
/// `archive_cache_bytes`; 0 keeps nothing.
#[pyfunction]
#[pyo3(name = "open", signature = (path, *, format=None, stream=None, time_base="first", chunk_bytes=262_144, archive_mode="point_in_time", archive_cache_bytes=archive::CACHE_BYTES))]
#[allow(clippy::too_many_arguments)]
pub fn open_recording(py: Python<'_>, path: &str, format: Option<&str>, stream: Option<&str>, time_base: &str, chunk_bytes: usize, archive_mode: &str, archive_cache_bytes: u64) -> PyResult<Recording> {
    open_assuming(py, path, format, stream, time_base, chunk_bytes, archive_mode, archive_cache_bytes, unievent_raw::Assume::named(format, None))
}

#[allow(clippy::too_many_arguments)]
pub fn open_assuming(py: Python<'_>, path: &str, format: Option<&str>, stream: Option<&str>, time_base: &str, chunk_bytes: usize, archive_mode: &str, archive_cache_bytes: u64, assume: unievent_raw::Assume) -> PyResult<Recording> {
    archive::check_mode(archive_mode)?;
    let tb = parse_time_base(time_base)?;
    if chunk_bytes < 64 {
        return Err(PyValueError::new_err("chunk_bytes must be at least 64"));
    }
    let kind = match format {
        Some(f) => Kind::parse(f).map_err(PyValueError::new_err)?,
        None => py.detach(|| crate::signals::run(|| sniff(path)))?.map_err(read_err)?,
    };
    open_kind(py, path, kind, stream, tb, chunk_bytes, archive_mode, archive_cache_bytes, assume)
}

#[allow(clippy::too_many_arguments)]
pub fn open_known(py: Python<'_>, path: &str, kind: Kind, stream: Option<&str>, time_base: &str, chunk_bytes: usize, archive_mode: &str, archive_cache_bytes: u64, assume: unievent_raw::Assume) -> PyResult<Recording> {
    archive::check_mode(archive_mode)?;
    let tb = parse_time_base(time_base)?;
    if chunk_bytes < 64 {
        return Err(PyValueError::new_err("chunk_bytes must be at least 64"));
    }
    open_kind(py, path, kind, stream, tb, chunk_bytes, archive_mode, archive_cache_bytes, assume)
}

enum Opened {
    Raw(RawReader<std::fs::File>),
    Dat(DatReader<std::fs::File>),
    Aedat(Aedat4Reader, unievent_aedat::StreamInfo),
}

/// A cut AEDAT4 (its data table past the end of the file) reads as its whole packets with the cut in the ledger;
/// `archive_mode="strict"` refuses it instead.
fn refuse_cut_aedat(rd: &Aedat4Reader, strict: bool, path: &str) -> Result<(), String> {
    match rd.counters.missing_table_at {
        Some(at) if strict => Err(format!("{path}: corrupt AEDAT4: FileDataTable at byte {at} is past the end of the {}-byte file, truncated file (archive_mode=\"strict\")", rd.file_size)),
        _ => Ok(()),
    }
}

fn open_reader(path: &str, kind: Kind, stream: Option<&str>, tb: TimeBase, chunk_bytes: usize, strict: bool) -> Result<(Opened, (u16, u16)), String> {
    match kind {
        Kind::Raw => {
            let rd = RawReader::open_with(path, tb).map_err(|e| crate::io_message(e, path))?.with_chunk_size(chunk_bytes);
            let g = rd.spec.geometry.map_or((2048, 2048), |g| (g.width, g.height));
            Ok((Opened::Raw(rd), g))
        }
        Kind::Dat => {
            let rd = DatReader::open(path).map_err(|e| crate::io_message(e, path))?.with_chunk_size(chunk_bytes);
            let g = rd.geometry.map_or((1 << 14, 1 << 14), |g| (g.width, g.height));
            Ok((Opened::Dat(rd), g))
        }
        Kind::Aedat4 => {
            let rd = Aedat4Reader::open(path).map_err(|e| crate::io_message(e, path))?;
            refuse_cut_aedat(&rd, strict, path)?;
            let s = rd.event_stream(stream).map_err(|e| crate::io_message(e, path))?.clone();
            let g = s.size.map_or((1 << 15, 1 << 15), |g| (g.width, g.height));
            Ok((Opened::Aedat(rd, s), g))
        }
        _ => Err(format!("{path}: no single-open read for this format")),
    }
}

impl Opened {
    fn upstream(&self) -> Option<String> {
        match self {
            Opened::Raw(rd) => crate::ledger::chain_in(&rd.header.fields).map(str::to_string),
            Opened::Dat(rd) => crate::ledger::chain_in(&rd.header.fields).map(str::to_string),
            Opened::Aedat(rd, _) => crate::ledger::chain_in(&unievent_open::aedat4_header(&rd.info_xml)).map(str::to_string),
        }
    }
}

fn source_of<O: OutSink>(opened: Opened, g: (u16, u16), path: &str) -> Box<dyn ChunkSource> {
    let src: Box<dyn ChunkSource> = match opened {
        Opened::Raw(rd) => Box::new(RawSrc::<O>::new(rd, g, None)),
        Opened::Dat(rd) => Box::new(DatSrc::<O>::new(rd, g)),
        Opened::Aedat(rd, s) => Box::new(crate::source::AedatSrc::<O>::from_reader(rd, s, g)),
    };
    Box::new(crate::path_source::PathSource::new(src, path.to_string()))
}

#[pyfunction]
#[pyo3(name = "_read", signature = (path, *, layout="aos", prefetch=0, format=None, stream=None, time_base="first", chunk_bytes=262_144, archive_mode="point_in_time", geometry=None, columns=None, chip=None, convention=None, time_unit=None, timestamp_unit=None, drop_columns=None, archive_cache_bytes=archive::CACHE_BYTES, strict_geometry=false))]
#[allow(clippy::too_many_arguments)]
pub fn read_path(py: Python<'_>, path: &str, layout: &str, prefetch: usize, format: Option<&str>, stream: Option<&str>, time_base: &str, chunk_bytes: usize, archive_mode: &str, geometry: Option<(u16, u16)>, columns: Option<&str>, chip: Option<&str>, convention: Option<&str>, time_unit: Option<&str>, timestamp_unit: Option<&str>, drop_columns: Option<Vec<String>>, archive_cache_bytes: u64, strict_geometry: bool) -> PyResult<Events> {
    let plain = format.is_none() && geometry.is_none() && columns.is_none() && chip.is_none() && convention.is_none() && time_unit.is_none() && timestamp_unit.is_none() && drop_columns.is_none() && !strict_geometry;
    if plain {
        let kind = py.detach(|| crate::signals::run(|| sniff(path)))?.map_err(read_err)?;
        if prefetch == 0 && matches!(kind, Kind::Raw | Kind::Dat | Kind::Aedat4) {
            archive::check_mode(archive_mode)?;
            let tb = parse_time_base(time_base)?;
            if chunk_bytes < 64 {
                return Err(PyValueError::new_err("chunk_bytes must be at least 64"));
            }
            let (p, st) = (path.to_string(), stream.map(str::to_string));
            let strict = archive_mode == "strict";
            let (opened, g) = py.detach(|| open_reader(&p, kind, st.as_deref(), tb, chunk_bytes, strict)).map_err(read_err)?;
            let upstream = opened.upstream();
            let layout = Layout::parse(layout).map_err(PyValueError::new_err)?;
            if layout == Layout::Aos {
                if let Opened::Aedat(rd, s) = &opened {
                    let total = rd.packets.iter().filter(|q| q.stream == s.id).try_fold(0u64, |a, q| q.elements.and_then(|e| u64::try_from(e).ok()).and_then(|e| a.checked_add(e)));
                    if let Some(n) = total.filter(|&n| n > 0 && n <= isize::MAX as u64 / 16) {
                        let (p2, st2) = (p.clone(), st.clone());
                        let done = py.detach(move || crate::signals::run(|| crate::into::whole_aedat_aos(&p2, st2.as_deref(), tb, g, n as usize)))?.map_err(read_err)?;
                        if let Some((chunk, ledger)) = done {
                            return Ok(Events::from_chunk(chunk, Some(ledger)).with_upstream(upstream));
                        }
                    }
                }
            }
            let (chunk, ledger) = py
                .detach(move || crate::signals::run(|| -> Result<(ChunkData, Option<LossLedger>), String> {
                    crate::signals::checkpoint();
                    let mut src = match layout {
                        Layout::Aos => source_of::<AosOut>(opened, g, &p),
                        Layout::Soa => source_of::<SoaOut>(opened, g, &p),
                    };
                    let c = src.read_all(layout, g)?;
                    let l = src.final_ledger();
                    crate::signals::checkpoint();
                    Ok((c, l))
                }))?
                .map_err(read_err)?;
            return Ok(Events::from_chunk(chunk, ledger).with_upstream(upstream));
        }
        if kind != Kind::Dataset {
            return open_known(py, path, kind, stream, time_base, chunk_bytes, archive_mode, archive_cache_bytes, Default::default())?.read_owned(py, layout, prefetch);
        }
    }
    crate::dataset_io::open_recording(py, path, format, stream, time_base, chunk_bytes, archive_mode, geometry, columns, chip, convention, time_unit, timestamp_unit, drop_columns, archive_cache_bytes, strict_geometry)?.read_owned(py, layout, prefetch)
}

#[allow(clippy::too_many_arguments)]
fn open_kind(py: Python<'_>, path: &str, kind: Kind, stream: Option<&str>, tb: TimeBase, chunk_bytes: usize, archive_mode: &str, cache: u64, assume: unievent_raw::Assume) -> PyResult<Recording> {
    let (p, st, am) = (path.to_string(), stream.map(str::to_string), archive_mode.to_string());
    let mut info = py.detach(|| probe(&p, kind, st.as_deref(), tb, chunk_bytes, &am, cache, &assume)).map_err(read_err)?;
    let geometry = info.geometry.unwrap_or(match kind {
        Kind::Raw => (2048, 2048),
        Kind::Dat => (1 << 14, 1 << 14),
        _ => (1 << 15, 1 << 15),
    });
    let stream = info.stream.clone().or(st);
    let (aedat, archive) = (info.aedat.clone(), info.archive.take());
    Ok(Recording { open: Opening { path: p, kind, stream, tb, chunk_bytes, geometry, mode: archive_mode.to_string(), count_slice: None, decoded: None, ns: false, aedat, archive, assume }, info, last: Arc::new(Mutex::new(None)) })
}

#[pymethods]
impl Recording {
    #[getter]
    fn path(&self) -> &str {
        &self.open.path
    }
    /// `"EVT2"`, `"EVT21"`, `"EVT3"`, `"DAT"`, `"AEDAT4"`, `"HDF5"` or `"MCAP"`.
    #[getter]
    fn format(&self) -> &str {
        &self.info.format
    }
    /// `(width, height)` from the header, or `None` when the file does not say.
    #[getter]
    fn geometry(&self) -> Option<(u16, u16)> {
        self.info.geometry
    }
    #[getter]
    fn file_size(&self) -> u64 {
        self.info.file_size
    }
    /// Whether a read decodes the whole file before its first event (dataset formats); a stream then holds it all.
    #[getter]
    fn whole_file(&self) -> bool {
        self.open.kind == Kind::Dataset
    }
    #[getter]
    fn time_base(&self) -> &'static str {
        tb_name(self.open.tb)
    }
    /// `"us"`, or `"ns"` for a dataset opened with `timestamp_unit="ns"`.
    #[getter]
    fn time_unit(&self) -> &'static str {
        if self.open.ns { "ns" } else { "us" }
    }
    /// Loss recorded upstream of this file (its `input_loss_ledger` chain), one `Ledger` per conversion hop, oldest
    /// first. A read's `Events.ledger` is this file's own decode, computed afresh; the two are never merged.
    #[getter]
    fn input_loss_chain(&self) -> PyResult<Vec<PyLedger>> {
        crate::ledger::chain_ledgers(crate::ledger::chain_in(&self.info.header))
    }
    #[getter]
    fn own_loss_ledger(&self) -> PyResult<Option<PyLedger>> {
        Ok(crate::ledger::chain_ledgers(crate::ledger::chain_in(&self.info.header))?.pop())
    }
    /// The header fields in file order, as a dict.
    #[getter]
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.info.header {
            d.set_item(k, v)?;
        }
        Ok(d)
    }
    /// AEDAT4: `(name, type, size)` of every stream in the file; empty for other formats.
    #[getter]
    fn streams<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.info.streams.iter().map(|(n, t, g)| (n.clone(), t.clone(), *g)))
    }
    /// The AEDAT4 event stream being read, or `None`.
    #[getter]
    fn event_stream(&self) -> Option<&str> {
        self.open.stream.as_deref()
    }

    #[getter]
    fn open_options<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let o = &self.open;
        let d = PyDict::new(py);
        let format = match (o.kind, o.assume.format) {
            (Kind::Raw, Some(unievent_evt::EvtFormat::Evt2)) => "evt2",
            (Kind::Raw, Some(unievent_evt::EvtFormat::Evt21)) => "evt21",
            (Kind::Raw, Some(unievent_evt::EvtFormat::Evt3)) => "evt3",
            (Kind::Raw, _) => "raw",
            (Kind::Dat, _) => "dat",
            (Kind::Aedat4, _) => "aedat4",
            (Kind::Hdf5, _) => "hdf5",
            (Kind::Mcap, _) => "mcap",
            (Kind::Dataset, _) => "dataset",
        };
        d.set_item("format", format)?;
        d.set_item("stream", o.stream.as_deref())?;
        d.set_item("time_base", tb_name(o.tb))?;
        d.set_item("chunk_bytes", o.chunk_bytes)?;
        if o.kind == Kind::Dataset {
            d.set_item("dataset", o.mode.as_str())?;
        } else {
            d.set_item("archive_mode", o.mode.as_str())?;
        }
        d.set_item("geometry", o.assume.geometry.map(|g| (g.width, g.height)))?;
        Ok(d)
    }

    #[getter]
    fn is_live(&self) -> bool {
        false
    }

    #[pyo3(signature = (workers=0))]
    fn build_index<'py>(&self, py: Python<'py>, workers: usize) -> PyResult<Bound<'py, PyDict>> {
        if self.open.kind != Kind::Raw || self.open.ns {
            return Err(PyValueError::new_err("a decoder-state index is built for RAW EVT3 files"));
        }
        let (path, tb) = (self.open.path.clone(), self.open.tb);
        let t0 = Instant::now();
        let (idx, saved) = py.detach(move || -> Result<_, String> {
            #[cfg(unix)]
            {
                let idx = unievent_raw::index::Evt3Index::build_with(&path, tb, workers).map_err(|e| e.to_string())?;
                let saved = idx.save(&path).map_err(|e| e.to_string())?;
                Ok((idx, saved))
            }
            #[cfg(not(unix))]
            {
                let _ = (path, tb, workers);
                Err("a decoder-state index is built on Unix only".to_string())
            }
        }).map_err(read_err)?;
        let d = PyDict::new(py);
        d.set_item("path", saved.to_string_lossy().to_string())?;
        d.set_item("cuts", idx.cuts.len())?;
        d.set_item("events", idx.events)?;
        d.set_item("monotone", idx.monotone)?;
        d.set_item("redone", idx.redone)?;
        d.set_item("seconds", t0.elapsed().as_secs_f64())?;
        d.set_item("bytes", std::fs::metadata(&saved).map(|m| m.len()).unwrap_or(0))?;
        Ok(d)
    }

    #[getter]
    fn duration(&self, py: Python<'_>) -> PyResult<Option<i64>> {
        if let Some(i) = state_index(&self.open) {
            return Ok(i.span.map(|(a, b)| b - a));
        }
        let o = self.open.clone();
        let req = if o.kind == Kind::Dataset {
            let d: unievent_datasets::Options = serde_json::from_str(&o.mode).map_err(|e| PyValueError::new_err(e.to_string()))?;
            unievent_open::Request { format: d.format, stream: d.stream, geometry: d.geometry, columns: d.columns, chip: d.chip, convention: d.convention, time_unit: d.time_unit, timestamp_unit: d.timestamp_unit, drop_columns: d.drop_columns, strict_geometry: d.strict_geometry, ..Default::default() }
        } else {
            unievent_open::Request { stream: o.stream.clone(), ..Default::default() }
        };
        let mut span = Span(None);
        py.detach(|| unievent_open::decode_all(&o.path, &req, o.tb, &mut span)).map_err(|e| read_err(e.to_string()))?;
        let per_us = if o.ns { 1000 } else { 1 };
        Ok(span.0.map(|(a, b)| (b - a) / per_us))
    }

    /// The ledger of the last read or stream of this recording that reached its end.
    fn ledger(&self) -> PyResult<PyLedger> {
        self.last.lock().unwrap_or_else(|e| e.into_inner()).clone().map(PyLedger::from_inner).ok_or_else(|| PyRuntimeError::new_err("no read of this recording has finished yet; iterate a stream to its end or call read()"))
    }

    /// Reads the whole file. Returns `Events` (with `.ledger`), in `layout` `"aos"` (structured, the default) or
    /// `"soa"` (columns). NumPy borrows the final owned event storage. Whole RAW/DAT structured reads use reusable decoder
    /// scratch for batched records; the NumPy views themselves do not copy the events.
    ///
    /// `out=` decodes into a writable `EVENT_DTYPE` array the caller owns and keeps (RAW, DAT, AEDAT4 and HDF5) and
    /// returns its first `n` rows; an array too small raises `ValueError` naming the size needed. See `read_into`.
    #[pyo3(signature = (layout="aos", prefetch=0, out=None))]
    fn read<'py>(&self, py: Python<'py>, layout: &str, prefetch: usize, out: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(out) = out {
            if layout != "aos" {
                return Err(PyValueError::new_err("out= takes EVENT_DTYPE records: layout must be 'aos'"));
            }
            let n = crate::into::read_into(py, self, out)?;
            let cap = out.len()? as u64;
            if n > cap {
                return Err(PyValueError::new_err(format!("out holds {cap} events and the recording holds {n}: pass an array of at least {n}")));
            }
            return out.get_item(pyo3::types::PySlice::new(py, 0, n as isize, 1));
        }
        self.read_owned(py, layout, prefetch).map(|e| Bound::new(py, e).map(|b| b.into_any()))?
    }

    /// Decodes the whole recording into `out`, a writable C-contiguous `EVENT_DTYPE` array the caller owns, and
    /// returns how many events the recording holds. The first `min(n, len(out))` rows are written; when `n` is larger
    /// nothing past `len(out)` is written and the ledger is not kept, so read again into an array of at least `n`.
    /// Reusing one array across reads maps no fresh memory, so the time does not depend on the host's free huge pages.
    fn read_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<u64> {
        crate::into::read_into(py, self, out)
    }

    fn _read_reuse(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<u64> {
        crate::into::read_rows(py, self, out, false)
    }

    /// `represent(self.read(layout="soa"), kind, **params)` built while the file decodes, without the event arrays:
    /// the same array and report. RAW, DAT, AEDAT4 and HDF5; `sparse=True` is not taken.
    #[pyo3(signature = (kind, *, ledger=None, report=false, preset=None, receipt=None, output=None, **params))]
    #[allow(clippy::too_many_arguments)]
    fn represent<'py>(slf: &Bound<'py, Self>, py: Python<'py>, kind: &str, ledger: Option<&Bound<'py, PyLedger>>, report: bool, preset: Option<&str>, receipt: Option<&Bound<'py, PyAny>>, output: Option<&str>, params: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.get();
        let dlpack = crate::represent::wants_dlpack(output)?;
        let receipt = receipt.filter(|r| !r.is_none() && !matches!(r.extract::<bool>(), Ok(false)));
        let with_report = report || receipt.is_some();
        let out = if kind == "stacked_histogram" || matches!(preset, Some("rvt" | "rvt_2024")) {
            if dlpack {
                return Err(pyo3::exceptions::PyTypeError::new_err("output='dlpack' covers count_image, time_surface and voxel_grid, not stacked_histogram"));
            }
            let ev = this.read(py, "soa", 0, None)?;
            crate::hist::represent_stacked(py, &ev, kind, None, ledger, with_report, preset, params)?
        } else {
            crate::into::represent(py, this, kind, ledger, with_report, preset, params, dlpack)?
        };
        match receipt {
            None => Ok(out),
            Some(mode) => py.import("event_vision_sdk.receipt")?.getattr("_recording_represent")?.call1((slf, kind, preset, params, out, report, mode)),
        }
    }
    /// `represent("voxel_grid", output="dlpack", **params)`: the voxel grid built while the file decodes, moved into
    /// a `DLPackBuffer` for `torch.from_dlpack` with no copy.
    #[pyo3(signature = (**params))]
    fn voxel_dlpack<'py>(&self, py: Python<'py>, params: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        crate::into::represent(py, self, "voxel_grid", None, false, None, params, true)
    }

    /// Iterates the events. See the package docs for the modes:
    ///
    /// - no `delta_t` and no `n_events`: the decoder's own chunks, or 65,536-event batches with `coalesce=True`;
    /// - `n_events=N`: slices of exactly N events (the last may be shorter);
    /// - `delta_t=D`: windows of D microseconds aligned to multiples of D (or to `start_ts`, in microseconds); a
    ///   window closes at the first event whose time is at or past its end. `skip_empty=False` also yields empty
    ///   windows. A nanosecond recording (`time_unit == "ns"`) scales both by 1000, so windows stay D microseconds;
    /// - both: whichever limit comes first.
    ///
    /// `layout="aos"` yields structured arrays of `EVENT_DTYPE`, `"soa"` yields `Events` with columns. A nanosecond
    /// recording yields `Events` in both layouts, so the unit travels with them. Arrays are
    /// read-only views of the decoder's buffers; a slice that spans two decode chunks is stitched (copied) once.
    /// `prefetch=k` decodes k chunks ahead on a worker thread.
    #[pyo3(signature = (*, delta_t=None, n_events=None, layout="aos", start_ts=None, skip_empty=true, prefetch=0, max_gap_windows=1_000_000, max_pending_events=8_000_000, coalesce=false))]
    #[allow(clippy::too_many_arguments)]
    fn stream(&self, py: Python<'_>, delta_t: Option<&Bound<'_, PyAny>>, n_events: Option<usize>, layout: &str, start_ts: Option<&Bound<'_, PyAny>>, skip_empty: bool, prefetch: usize, max_gap_windows: u64, max_pending_events: usize, coalesce: bool) -> PyResult<EventStream> {
        let (delta_t, start_ts) = (crate::slicer::micros(delta_t, "delta_t")?, crate::slicer::micros(start_ts, "start_ts")?);
        let layout = Layout::parse(layout).map_err(PyValueError::new_err)?;
        let batch_target = if coalesce { Some(n_events.unwrap_or(1 << 16).min(1 << 16)) } else { None };
        let n_events = if delta_t.is_none() && batch_target.is_some() { n_events.or(batch_target) } else { n_events };
        let scale = |v: Option<i64>, what: &str| -> PyResult<Option<i64>> {
            if !self.open.ns { return Ok(v); }
            v.map(|v| v.checked_mul(1000).ok_or_else(|| PyValueError::new_err(format!("{what} {v} us overflows nanoseconds")))).transpose()
        };
        let (delta_t, start_ts) = (scale(delta_t, "delta_t")?, scale(start_ts, "start_ts")?);
        let mut plan = Plan { delta_t, n_events, start_ts, skip_empty, max_gap_windows, max_pending_events, trim: false };
        let index = match (start_ts, delta_t) {
            (Some(_), Some(_)) => state_index(&self.open).filter(|i| i.monotone),
            _ => None,
        };
        let cut = index.as_ref().and_then(|i| start_ts.and_then(|s| i.find(s))).copied();
        plan.trim = index.is_some();
        let mut opening = self.open.clone();
        if opening.kind == Kind::Aedat4 { opening.count_slice = batch_target; }
        if delta_t.is_none() {
            if let Some(n) = n_events {
                if n >= 1024 && opening.chunk_bytes >= 262_144 && opening.kind == Kind::Raw { opening.count_slice = Some(n.min(1_000_000)); }
                if opening.kind == Kind::Dat {
                    // DAT has exactly one event per eight bytes: decode directly into count-sized owners.
                    opening.chunk_bytes = n.saturating_mul(8).clamp(64, 8_000_000);
                }
            }
        }
        let src = py.detach(|| crate::signals::run(|| {
            let src = if cut.is_some() { make_source_at(&opening, layout, prefetch, cut.as_ref()) } else { make_stream_source(&opening, layout, prefetch) }.map_err(read_err)?;
            Ok::<_, PyErr>(src)
        }))??;
        Ok(EventStream::new(src, plan, layout, self.open.geometry, Some(self.last.clone()))?.in_ns(self.open.ns))
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<EventStream> {
        self.stream(py, None, None, "aos", None, true, 0, 1_000_000, 8_000_000, false)
    }

    fn __repr__(&self) -> String {
        format!("Recording({:?}, format={}, geometry={:?}, {} bytes)", self.open.path, self.info.format, self.info.geometry, self.info.file_size)
    }
}

impl Recording {
    fn read_owned(&self, py: Python<'_>, layout: &str, prefetch: usize) -> PyResult<Events> {
        let layout = Layout::parse(layout).map_err(PyValueError::new_err)?;
        let (o, last) = (self.open.clone(), self.last.clone());
        let geometry = self.open.geometry;
        let (chunk, ledger) = py
            .detach(move || crate::signals::run(|| -> Result<(ChunkData, Option<LossLedger>), String> {
                crate::signals::checkpoint();
                let mut src = make_source(&o, layout, prefetch)?;
                let c = src.read_all(layout, geometry)?;
                let l = src.final_ledger();
                crate::signals::checkpoint();
                Ok((c, l))
            }))?
            .map_err(read_err)?;
        *last.lock().unwrap_or_else(|e| e.into_inner()) = ledger.clone();
        Ok(Events::from_chunk(chunk, ledger).in_ns(self.open.ns).with_upstream(crate::ledger::chain_in(&self.info.header).map(str::to_string)))
    }
}

// ---- EventStream ----

#[derive(Default, Clone, Copy)]
struct Stats {
    events: u64,
    slices: u64,
    chunks: u64,
}

struct State {
    src: Box<dyn ChunkSource>,
    slicer: Slicer,
    eof: bool,
    closed: bool,
    layout: Layout,
    geometry: (u16, u16),
    window: Option<(i64, i64)>,
    split: bool,
    stats: Stats,
    bytes: u64,
    triggers: Vec<Trig>,
    final_ledger: Option<LossLedger>,
    sink: Option<Arc<Mutex<Option<LossLedger>>>>,
    /// The source's error, raised once the slices it already handed over are delivered.
    error: Option<String>,
    t_start: Instant,
    decode_s: f64,
    live: bool,
    idle: bool,
}

enum Step {
    Slice(Slice),
    Pull,
    Fail(String),
    End,
}

impl State {
    fn step(&mut self) -> Step {
        if self.closed {
            return Step::End;
        }
        if let Some(s) = self.slicer.next(self.eof) {
            return Step::Slice(s);
        }
        if self.live && self.idle {
            // a live stream that has gone quiet delivers what it holds rather than wait for a window to close
            self.idle = false;
            if let Some(s) = self.slicer.flush() {
                return Step::Slice(s);
            }
        }
        if self.eof {
            self.error.take().map_or(Step::End, Step::Fail)
        } else {
            Step::Pull
        }
    }

    fn pull(&mut self) -> Result<(), String> {
        let t0 = Instant::now();
        let r = self.src.next();
        self.decode_s += t0.elapsed().as_secs_f64();
        self.triggers.extend(self.src.take_triggers());
        match r {
            Ok(Some(c)) => {
                self.idle = c.len() == 0;
                self.stats.chunks += 1;
                self.slicer.push(c);
                Ok(())
            }
            Ok(None) => {
                self.finish();
                Ok(())
            }
            // The slicer may hold a partial slice of what the source gave before it failed: that goes first.
            Err(e) => {
                self.finish();
                self.error = Some(e);
                Ok(())
            }
        }
    }

    fn deliver(&mut self, s: &Slice) -> (Layout, (u16, u16)) {
        self.stats.slices += 1;
        self.stats.events += s.len as u64;
        self.window = s.window;
        self.split = s.split;
        (self.layout, self.geometry)
    }

    fn finish(&mut self) {
        self.eof = true;
        self.bytes = self.src.bytes_read();
        if self.final_ledger.is_none() {
            self.final_ledger = self.src.final_ledger();
            if let (Some(s), Some(l)) = (&self.sink, &self.final_ledger) {
                *s.lock().unwrap_or_else(|e| e.into_inner()) = Some(l.clone());
            }
        }
    }
}

/// An iterator over a recording or a live camera. Yields structured arrays (`layout="aos"`) or `Events`
/// (`layout="soa"`). Use it in a `for` loop or a `with` block; closing it (or dropping it) stops any reader thread.
#[pyclass(frozen, module = "event_vision_sdk", name = "EventStream")]
pub struct EventStream {
    creator_pid: u32,
    ns: bool,
    exported: AtomicBool,
    st: ManuallyDrop<Arc<Mutex<State>>>,
}

impl EventStream {
    pub fn new(src: Box<dyn ChunkSource>, plan: Plan, layout: Layout, geometry: (u16, u16), sink: Option<Arc<Mutex<Option<LossLedger>>>>) -> PyResult<EventStream> {
        let slicer = Slicer::new(plan).map_err(PyValueError::new_err)?;
        let live = src.is_live();
        Ok(EventStream {
            creator_pid: std::process::id(),
            ns: false,
            exported: AtomicBool::new(false),
            st: ManuallyDrop::new(Arc::new(Mutex::new(State {
                src,
                slicer,
                eof: false,
                closed: false,
                layout,
                geometry,
                window: None,
                split: false,
                stats: Stats::default(),
                bytes: 0,
                triggers: Vec::new(),
                final_ledger: None,
                sink,
                error: None,
                t_start: Instant::now(),
                decode_s: 0.0,
                live,
                idle: false,
            }))),
        })
    }

    fn in_ns(mut self, ns: bool) -> EventStream {
        self.ns = ns;
        self
    }

    fn check_process(&self) -> PyResult<()> {
        #[cfg(feature = "test-seams")]
        if std::env::var("EVENT_VISION_SDK_TEST_INHERIT").is_ok_and(|v| v == "1") {
            return Ok(());
        }
        if self.creator_pid != std::process::id() {
            return Err(PyRuntimeError::new_err("open the stream after fork"));
        }
        Ok(())
    }

    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, State>> {
        self.check_process()?;
        loop {
            match self.st.try_lock() {
                Ok(state) => return Ok(state),
                Err(std::sync::TryLockError::Poisoned(error)) => return Ok(error.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    // A detached pull may poll signals while it owns the state. A
                    // Python accessor waiting here must let that thread acquire the GIL.
                    Python::attach(|py| py.detach(|| {
                        #[cfg(feature = "test-seams")]
                        crate::test_control::checkpoint("reader.contention");
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }));
                }
            }
        }
    }

    pub fn export(py: Python<'_>, piece: Piece, layout: Layout, geometry: (u16, u16)) -> PyResult<Py<PyAny>> {
        match layout {
            Layout::Aos => Ok(aos_view(py, &piece)?.into_any().unbind()),
            Layout::Soa => Ok(Py::new(py, Events::new(piece, geometry, None))?.into_any()),
        }
    }

    fn next_piece(&self, py: Python<'_>) -> PyResult<Option<(Piece, Layout, (u16, u16))>> {
        loop {
            let mut st = self.lock()?;
            match st.step() {
                Step::Slice(s) => {
                    let (layout, geometry) = st.deliver(&s);
                    drop(st);
                    return Ok(Some((s.into_piece(layout, geometry), layout, geometry)));
                }
                Step::Fail(e) => return Err(read_err(e)),
                Step::End => return Ok(None),
                Step::Pull => {
                    drop(st);
                    self.check_process()?;
                    py.detach(|| crate::signals::run(|| self.st.lock().unwrap_or_else(|e| e.into_inner()).pull()))?.map_err(read_err)?;
                    py.check_signals()?;
                }
            }
        }
    }
}

/// An Arrow export of a stream. It shares the stream's state and pulls without the GIL, so an Arrow consumer's own
/// threads never wait on a Python thread (an exiting interpreter holds the GIL while DuckDB finishes its scan), and a
/// Ctrl-C stays pending for Python instead of turning into a stream error.
struct ArrowBatches {
    st: ManuallyDrop<Arc<Mutex<State>>>,
    creator_pid: u32,
    ns: bool,
    geometry: (u16, u16),
}

impl arrow::Batches for ArrowBatches {
    fn schema(&self) -> arrow::ArrowSchema {
        arrow::events_schema(self.ns, self.geometry)
    }
    fn next(&mut self) -> Result<Option<arrow::ArrowArray>, String> {
        if self.creator_pid != std::process::id() {
            return Err("open the stream after fork".into());
        }
        #[cfg(feature = "test-seams")]
        crate::test_control::checkpoint("arrow.next");
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match st.step() {
                Step::Slice(s) => {
                    let (layout, geometry) = st.deliver(&s);
                    drop(st);
                    return Ok(Some(arrow::export(&to_soa(&s.into_piece(layout, geometry)))));
                }
                Step::Fail(e) => return Err(e),
                Step::End => return Ok(None),
                Step::Pull => st.pull()?,
            }
        }
    }
}

impl Drop for ArrowBatches {
    fn drop(&mut self) {
        if self.creator_pid == std::process::id() {
            // SAFETY: dropped once; in a forked child the shared state is abandoned, as in `EventStream`.
            unsafe { ManuallyDrop::drop(&mut self.st) }
        }
    }
}

impl Drop for EventStream {
    fn drop(&mut self) {
        if self.creator_pid == std::process::id() {
            // SAFETY: this is the only normal destruction of the state. In a forked
            // child it is deliberately abandoned before any inherited lock or join.
            unsafe { ManuallyDrop::drop(&mut self.st); }
        }
    }
}

#[pymethods]
impl EventStream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.check_process()?;
        Ok(slf)
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if self.exported.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err("this stream was exported to Arrow (__arrow_c_stream__); read its batches there"));
        }
        let Some((piece, layout, geometry)) = self.next_piece(py)? else { return Ok(None) };
        if self.ns {
            return Ok(Some(Py::new(py, Events::new(piece, geometry, None).in_ns(true))?.into_any()));
        }
        Self::export(py, piece, layout, geometry).map(Some)
    }

    /// The remaining slices as an Arrow stream of record batches (Arrow PyCapsule interface). It consumes this
    /// stream: Python iteration then raises `RuntimeError`. Column slices (`layout="soa"`) are the decoder's buffers with no copy; structured slices are
    /// converted to columns batch by batch.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(slf: &Bound<'py, Self>, requested_schema: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let me = slf.get();
        let geometry = me.lock()?.geometry;
        let src = ArrowBatches { st: ManuallyDrop::new(Arc::clone(&me.st)), creator_pid: me.creator_pid, ns: me.ns, geometry };
        let capsule = arrow::stream_capsule(slf.py(), arrow::stream(Box::new(src)))?;
        me.exported.store(true, Ordering::Release);
        Ok(capsule)
    }

    /// `"us"`, or `"ns"` when the recording carries nanoseconds; `window` is then in nanoseconds.
    #[getter]
    fn time_unit(&self) -> &'static str {
        if self.ns { "ns" } else { "us" }
    }

    /// `(t0, t1)` of the last time slice, or `None` (native and `n_events` slices have no window).
    #[getter]
    fn window(&self) -> PyResult<Option<(i64, i64)>> {
        Ok(self.lock()?.window)
    }

    /// Whether the last window was delivered partially because of a cap or live idle.
    #[getter]
    fn split(&self) -> PyResult<bool> { Ok(self.lock()?.split) }

    #[getter]
    fn layout(&self) -> PyResult<&'static str> {
        Ok(self.lock()?.layout.name())
    }

    #[getter]
    fn geometry(&self) -> PyResult<(u16, u16)> {
        Ok(self.lock()?.geometry)
    }

    /// True once the stream has delivered its last slice or been closed.
    #[getter]
    fn done(&self) -> PyResult<bool> {
        let st = self.lock()?;
        Ok(st.closed || (st.eof && st.slicer.pending() == 0))
    }

    /// Counters: `events` and `slices` delivered, decode `chunks` pulled, `bytes_read`, `out_of_order`,
    /// `skipped_windows`, `decode_s` (time spent in the reader) and `elapsed_s`.
    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.lock()?;
        let d = PyDict::new(py);
        d.set_item("events", st.stats.events)?;
        d.set_item("slices", st.stats.slices)?;
        d.set_item("chunks", st.stats.chunks)?;
        d.set_item("bytes_read", if st.eof { st.bytes } else { st.src.bytes_read() })?;
        d.set_item("out_of_order", st.slicer.stats.out_of_order)?;
        d.set_item("skipped_windows", st.slicer.stats.skipped_windows)?;
        d.set_item("decode_s", st.decode_s)?;
        d.set_item("elapsed_s", st.t_start.elapsed().as_secs_f64())?;
        Ok(d)
    }

    /// The loss ledger. For RAW and `.dat` it is valid at any time (what has been read so far); AEDAT4, HDF5 and
    /// prefetching streams produce theirs when the stream ends.
    fn ledger(&self) -> PyResult<PyLedger> {
        let st = self.lock()?;
        if let Some(l) = &st.final_ledger {
            return Ok(PyLedger::from_inner(l.clone()));
        }
        st.src.ledger().map(PyLedger::from_inner).ok_or_else(|| PyRuntimeError::new_err("ledger unavailable while this worker stream is active; exhaust it for full accounting or close() for partial accounting"))
    }

    /// External triggers seen so far, as a dict of arrays `t`, `id`, `value`.
    fn triggers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut st = self.lock()?;
        let extra = st.src.take_triggers();
        st.triggers.extend(extra);
        let d = PyDict::new(py);
        d.set_item("t", PyArray1::from_vec(py, st.triggers.iter().map(|t| t.t).collect::<Vec<i64>>()))?;
        d.set_item("id", PyArray1::from_vec(py, st.triggers.iter().map(|t| t.id).collect::<Vec<u8>>()))?;
        d.set_item("value", PyArray1::from_vec(py, st.triggers.iter().map(|t| t.value).collect::<Vec<bool>>()))?;
        Ok(d)
    }

    /// Stops the stream: any reader thread is stopped and later `next()` calls end the iteration.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.check_process()?;
        py.detach(|| crate::signals::run(|| -> PyResult<()> {
        let mut st = self.lock()?;
        if !st.closed {
            st.eof = true;
            st.bytes = st.src.bytes_read();
            let mut ledger = st.final_ledger.clone().or_else(|| st.src.cancel()).unwrap_or_default();
            // Decoding may have run ahead of delivery. Past this delivery cut the consumer has unknown coverage.
            if st.final_ledger.is_none() || st.slicer.pending() > 0 {
                ledger.record(unievent_evidence::Stage::Io, unievent_evidence::Cause::CoverageGap, 0, 0,
                    unievent_core::count::Count::at_least(unievent_core::Unit::Events, 0), Some(st.stats.events));
            }
            st.closed = true;
            st.final_ledger = Some(ledger.clone());
            if let Some(sink) = &st.sink {
                *sink.lock().unwrap_or_else(|e| e.into_inner()) = Some(ledger);
            }
            st.src = Box::new(Closed);
        }
        Ok(())
        }))?
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.check_process()?;
        Ok(slf)
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }

    fn __repr__(&self) -> PyResult<String> {
        let st = self.lock()?;
        Ok(format!("EventStream(layout={}, events={}, slices={}, done={})", st.layout.name(), st.stats.events, st.stats.slices, st.closed || st.eof))
    }
}

/// What a closed stream's source becomes: nothing.
struct Closed;

impl ChunkSource for Closed {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        Ok(None)
    }
    fn ledger(&self) -> Option<LossLedger> {
        None
    }
    fn take_triggers(&mut self) -> Vec<Trig> {
        Vec::new()
    }
}

#[cfg(test)]
mod hdf5_whole_tests {
    use super::*;
    use crate::sinks::OutSink;
    use std::sync::Mutex;
    use unievent_core::{CdSpare, ClockEpoch, EventCD, Sink, Timestamp};

    #[derive(Default, Debug)]
    struct Trace {
        reserves: Vec<usize>,
        seals: Vec<(bool, usize)>,
        creates: Vec<(bool, usize)>,
    }

    static TRACE: Mutex<Trace> = Mutex::new(Trace {
        reserves: Vec::new(), seals: Vec::new(), creates: Vec::new(),
    });

    struct Tracking<O: OutSink, const WHOLE: bool>(O);
    type TrackingOut = Tracking<AosOut, false>;

    impl<O: OutSink, const WHOLE: bool> Sink for Tracking<O, WHOLE> {
        fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) { self.0.cd(x, y, p, t); }
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: Timestamp, mask: u32) { self.0.cd_vector(x, y, p, t, mask); }
        fn cd_columns(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[Timestamp]) { self.0.cd_columns(x, y, p, t); }
        fn reserve_events(&mut self, n: usize) {
            TRACE.lock().unwrap().reserves.push(n);
            self.0.reserve_events(n);
        }
        fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> { self.0.cd_slots(n) }
        fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> { self.0.cd_spare(n) }
        fn cd_commit(&mut self, n: usize) { self.0.cd_commit(n); }
        fn trigger(&mut self, t: Timestamp, id: u8, value: bool) { self.0.trigger(t, id, value); }
        fn others(&mut self, t: Timestamp, subtype: u16, payload: u32) { self.0.others(t, subtype, payload); }
        fn clock_epoch(&mut self, epoch: ClockEpoch, t: Timestamp) { self.0.clock_epoch(epoch, t); }
        fn flush(&mut self) { self.0.flush(); }
        fn coalesces_flushes(&self) -> bool { self.0.coalesces_flushes() }
    }

    impl<O: OutSink, const WHOLE: bool> OutSink for Tracking<O, WHOLE> {
        type Whole = Tracking<O::Whole, true>;
        fn layout() -> Layout { O::layout() }
        fn create(geometry: (u16, u16), cap: usize) -> Self {
            TRACE.lock().unwrap().creates.push((WHOLE, cap));
            Self(O::create(geometry, cap))
        }
        fn count(&self) -> usize { self.0.count() }
        fn take(&mut self, next_cap: usize) -> ChunkData {
            TRACE.lock().unwrap().seals.push((WHOLE, next_cap));
            self.0.take(next_cap)
        }
        fn drain_triggers(&mut self) -> Vec<Trig> { self.0.drain_triggers() }
    }

    fn fixture_opening() -> Opening {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../unievent-hdf5/fixtures/tiny_1.hdf5");
        let rd = Hdf5Reader::open(&path).unwrap();
        assert_eq!(rd.len(), 1, "committed tiny fixture must remain a one-event recording");
        let geometry = rd.geometry();
        let geometry = (geometry.width, geometry.height);
        Opening {
            path: path.to_str().unwrap().into(), kind: Kind::Hdf5, stream: None,
            tb: TimeBase::Absolute, chunk_bytes: 262_144, geometry,
            mode: "point_in_time".into(), count_slice: None, decoded: None, ns: false, aedat: None, archive: None, assume: Default::default(),
        }
    }

    #[test]
    fn hdf5_whole_uses_one_final_owner_and_reader_capacity_hint() {
        for prefetch in [0, 2] {
            *TRACE.lock().unwrap() = Trace::default();
            let opening = fixture_opening();
            let mut source = make::<TrackingOut>(&opening, prefetch, None).unwrap();
            let events = source.read_all(Layout::Aos, opening.geometry).unwrap();
            assert_eq!(events.len(), 1);
            let trace = TRACE.lock().unwrap();
            assert_eq!(trace.reserves, vec![1, 1], "the dedicated whole hint and unchanged HDF5 reader hint must reach the final sink");
            assert_eq!(trace.creates, vec![(true, 0)], "whole read must create the associated Whole sink without an infallible file-sized allocation");
            assert_eq!(trace.seals, vec![(true, 0)], "whole read must seal exactly one final owner");
        }
    }

    #[test]
    fn hdf5_whole_does_not_replay_after_exhaustion() {
        let opening = fixture_opening();
        let mut source = make::<AosOut>(&opening, 0, None).unwrap();
        assert_eq!(source.read_all(Layout::Aos, opening.geometry).unwrap().len(), 1);
        let ledger = source.final_ledger().unwrap().to_json();
        assert_eq!(source.bytes_read(), std::fs::metadata(&opening.path).unwrap().len());
        assert!(source.next().unwrap().is_none());
        assert_eq!(source.read_all(Layout::Aos, opening.geometry).unwrap().len(), 0);
        assert_eq!(source.final_ledger().unwrap().to_json(), ledger);
    }

    #[test]
    fn hdf5_whole_collects_worker_remainder() {
        let opening = fixture_opening();
        let mut source = make::<AosOut>(&opening, 0, None).unwrap();
        assert_eq!(source.next().unwrap().unwrap().len(), 1);
        assert_eq!(source.read_all(Layout::Aos, opening.geometry).unwrap().len(), 0);
        let mut whole = make::<AosOut>(&opening, 0, None).unwrap();
        assert_eq!(whole.read_all(Layout::Aos, opening.geometry).unwrap().len(), 1);
        assert_eq!(source.final_ledger().unwrap().to_json(), whole.final_ledger().unwrap().to_json());
        assert_eq!(source.bytes_read(), whole.bytes_read());
    }

    #[test]
    fn hdf5_whole_stream_cancel_keeps_file_acquisition_before_first_pull() {
        let opening = fixture_opening();
        let mut whole = make::<AosOut>(&opening, 0, None).unwrap();
        whole.read_all(Layout::Aos, opening.geometry).unwrap();
        let acquisition = whole.final_ledger().unwrap().acquisition();
        for layout in [Layout::Aos, Layout::Soa] {
            let mut stream = make_stream_source(&opening, layout, 0).unwrap();
            assert_eq!(stream.cancel().unwrap().acquisition(), acquisition);
            assert!(stream.next().unwrap().is_none());
        }
    }
}

struct Span(Option<(i64, i64)>);

impl unievent_core::Sink for Span {
    fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: i64, mask: u32) {
        if mask != 0 {
            self.cd(0, 0, 0, t);
        }
    }
    fn cd(&mut self, _x: u16, _y: u16, _p: u8, t: i64) {
        self.0 = Some(self.0.map_or((t, t), |(a, b)| (a.min(t), b.max(t))));
    }
    fn trigger(&mut self, _t: i64, _id: u8, _value: bool) {}
    fn others(&mut self, _t: i64, _subtype: u16, _payload: u32) {}
    fn clock_epoch(&mut self, _epoch: unievent_core::ClockEpoch, _t: i64) {}
    fn flush(&mut self) {}
}
