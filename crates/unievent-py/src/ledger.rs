//! The loss ledger as Python objects.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::{Arc, Mutex};
use serde_json::Value;
use unievent_core::ids::{StreamId, BootId, ClockEpochId};
use unievent_evidence::{AcquisitionId, BranchId, IncidentId, PollerId, Scoped};
use unievent_core::count::{Certainty, Count, Unit};
use unievent_evidence::{Cause, Declaration, Incident, LossLedger, LossRecord, Note, Spans, Stage, Witness};

const STAGES: [(&str, Stage); 6] = [
    ("Capture", Stage::Capture),
    ("Transport", Stage::Transport),
    ("Decode", Stage::Decode),
    ("Filter", Stage::Filter),
    ("Represent", Stage::Represent),
    ("Io", Stage::Io),
];

const CAUSES: [(&str, Cause); 27] = [
    ("BeforeTimeBase", Cause::BeforeTimeBase),
    ("ReservedWord", Cause::ReservedWord),
    ("OutOfGeometry", Cause::OutOfGeometry),
    ("InvalidVectorBase", Cause::InvalidVectorBase),
    ("UnsupportedEventClass", Cause::UnsupportedEventClass),
    ("TruncatedStream", Cause::TruncatedStream),
    ("ReceiverDiscard", Cause::ReceiverDiscard),
    ("MissingFrameMarker", Cause::MissingFrameMarker),
    ("MarkerMidFrame", Cause::MarkerMidFrame),
    ("MarkerUnresolved", Cause::MarkerUnresolved),
    ("BufferError", Cause::BufferError),
    ("SequenceGap", Cause::SequenceGap),
    ("FrameGap", Cause::FrameGap),
    ("SensorTimeHole", Cause::SensorTimeHole),
    ("QueueOverflow", Cause::QueueOverflow),
    ("CorruptPacket", Cause::CorruptPacket),
    ("IntentionalFilter", Cause::IntentionalFilter),
    ("OutsideTimeWindow", Cause::OutsideTimeWindow),
    ("Unknown", Cause::Unknown),
    ("SourceError", Cause::SourceError),
    ("WriteError", Cause::WriteError),
    ("InvalidLength", Cause::InvalidLength),
    ("CoverageGap", Cause::CoverageGap),
    ("DeclaredStartupGap", Cause::DeclaredStartupGap),
    ("VerifiedEmptyTail", Cause::VerifiedEmptyTail),
    ("TimestampRegression", Cause::TimestampRegression),
    ("DroppedColumn", Cause::DroppedColumn),
];

fn stage_of(s: &str) -> PyResult<Stage> {
    STAGES.iter().find(|(n, _)| n.eq_ignore_ascii_case(s)).map(|x| x.1).ok_or_else(|| PyValueError::new_err(format!("unknown stage '{s}'; stages are {}", STAGES.map(|x| x.0).join(", "))))
}

fn cause_of(s: &str) -> PyResult<Cause> {
    CAUSES.iter().find(|(n, _)| n.eq_ignore_ascii_case(s)).map(|x| x.1).ok_or_else(|| PyValueError::new_err(format!("unknown cause '{s}'; causes are {}", CAUSES.map(|x| x.0).join(", "))))
}

fn stage_name(s: Stage) -> String {
    format!("{s:?}")
}

fn cause_name(c: Cause) -> String {
    format!("{c:?}")
}

/// A count with an interval: the true number of events lies in `[lo, hi]`; `hi` is `None` when no upper bound is
/// known, so "unknown" is `[0, None]` and never zero.
#[pyclass(frozen, get_all, module = "event_vision_sdk", name = "Interval", eq, hash)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Interval {
    pub lo: u64,
    pub hi: Option<u64>,
    /// `"exact"`, `"between"` or `"unknown"`.
    pub certainty: String,
}

impl Interval {
    pub fn from_count(c: Count) -> Interval {
        let certainty = match c.certainty() {
            Certainty::Exact => "exact",
            Certainty::Bounded => "between",
            Certainty::Unknown => "unknown",
        };
        Interval { lo: c.lo(), hi: c.hi(), certainty: certainty.into() }
    }
}

#[pymethods]
impl Interval {
    /// `Interval(lo, hi=None, certainty=None)`: `hi=None` has no upper bound. The certainty defaults to `"exact"`
    /// when `hi == lo`, `"between"` for a bounded interval and `"unknown"` when there is no upper bound.
    #[new]
    #[pyo3(signature = (lo, hi=None, certainty=None))]
    fn new(lo: u64, hi: Option<u64>, certainty: Option<&str>) -> PyResult<Interval> {
        if hi.is_some_and(|h| h < lo) {
            return Err(PyValueError::new_err("hi is below lo"));
        }
        let default = match hi {
            Some(h) if h == lo => "exact",
            Some(_) => "between",
            None => "unknown",
        };
        let certainty = certainty.unwrap_or(default);
        if !matches!(certainty, "exact" | "between" | "unknown") {
            return Err(PyValueError::new_err("certainty is 'exact', 'between' or 'unknown'"));
        }
        Ok(Interval { lo, hi, certainty: certainty.into() })
    }

    /// Whether `n` lies in the interval.
    fn contains(&self, n: u64) -> bool {
        n >= self.lo && self.hi.map_or(true, |h| n <= h)
    }
    fn __repr__(&self) -> String {
        match self.hi {
            Some(h) if h == self.lo => format!("Interval(exactly {})", self.lo),
            Some(h) => format!("Interval({}..={})", self.lo, h),
            None => format!("Interval(at least {})", self.lo),
        }
    }
}

/// One witness's counts for one stage and cause.
#[pyclass(frozen, get_all, module = "event_vision_sdk", name = "LossRecord", eq)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PyLossRecord {
    pub stage: String,
    pub cause: String,
    pub frames: u64,
    pub packets: u64,
    pub words: u64,
    pub bytes: u64,
    pub events: Interval,
    pub first_offset: Option<u64>,
}

impl PyLossRecord {
    fn from_record(r: &LossRecord) -> Self {
        PyLossRecord {
            stage: stage_name(r.stage),
            cause: cause_name(r.cause),
            frames: r.frames,
            packets: r.packets,
            words: r.words,
            bytes: r.bytes,
            events: Interval::from_count(r.events),
            first_offset: r.first_offset,
        }
    }
}

#[pymethods]
impl PyLossRecord {
    fn __repr__(&self) -> String {
        format!("LossRecord({}/{}, events={}, words={}, bytes={})", self.stage, self.cause, self.events.__repr__(), self.words, self.bytes)
    }
}

fn spans_dict<'py>(py: Python<'py>, s: &Spans) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    if let Some(x) = s.seq {
        d.set_item("seq", (x.scope.0 .0, x.scope.1 .0, x.start, x.end))?;
    }
    if let Some(x) = s.ticks {
        d.set_item("ticks", (x.scope.0, x.start, x.end))?;
    }
    if let Some(x) = s.poll {
        d.set_item("poll", (x.scope.0, x.start, x.end))?;
    }
    Ok(d)
}

/// A witness of an incident: its record and where it places the loss.
#[pyclass(frozen, module = "event_vision_sdk", name = "Witness")]
pub struct PyWitness {
    w: Witness,
}

#[pymethods]
impl PyWitness {
    #[getter]
    fn record(&self) -> PyLossRecord {
        PyLossRecord::from_record(&self.w.record)
    }
    /// `{"seq": (stream, boot, start, end), "ticks": (epoch, start, end), "poll": (poller, start, end)}`, only the
    /// domains the witness carries.
    #[getter]
    fn spans<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        spans_dict(py, &self.w.spans)
    }
}

/// One loss (or exclusion), seen by one or more witnesses.
#[pyclass(frozen, module = "event_vision_sdk", name = "Incident")]
pub struct PyIncident {
    i: Incident,
}

#[pymethods]
impl PyIncident {
    /// `(acquisition, branch, number)`.
    #[getter]
    fn id(&self) -> (u64, u32, u64) {
        (self.i.id.acq.get(), self.i.id.branch.0, self.i.id.n)
    }
    #[getter]
    fn events(&self) -> Interval {
        Interval::from_count(self.i.events())
    }
    #[getter]
    fn witnesses(&self) -> Vec<PyWitness> {
        self.i.witnesses.iter().map(|w| PyWitness { w: *w }).collect()
    }
}

/// What was lost, where and why, with an interval for every count.
///
/// Every read returns one. `records` sums the witnesses by stage and cause; `events_lost` counts unique source
/// events (witnesses of one event never add up past it). A clean ledger (`is_clean`) has no incident and no anomaly.
#[pyclass(frozen, module = "event_vision_sdk", name = "Ledger")]
pub struct PyLedger {
    inner: Mutex<LossLedger>,
}

impl PyLedger {
    pub fn from_inner(l: LossLedger) -> PyLedger {
        PyLedger { inner: Mutex::new(l) }
    }
    pub fn update<R>(&self, f: impl FnOnce(&mut LossLedger) -> R) -> R {
        f(&mut self.inner.lock().unwrap_or_else(|e| e.into_inner()))
    }
    pub fn snapshot(&self) -> LossLedger {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

fn count_arg(events: &Bound<'_, PyAny>) -> PyResult<Count> {
    if events.is_none() {
        return Ok(Count::at_least(Unit::Events, 0));
    }
    if let Ok(n) = events.extract::<u64>() {
        return Ok(Count::exact(Unit::Events, n));
    }
    let (lo, hi): (u64, Option<u64>) = events.extract().map_err(|_| PyValueError::new_err("events is an int (exact), None (unknown) or a (lo, hi) pair with hi=None for no upper bound"))?;
    match hi {
        None => Ok(Count::at_least(Unit::Events, lo)),
        Some(h) => Count::between(Unit::Events, lo, h).ok_or_else(|| PyValueError::new_err("events: hi is below lo")),
    }
}

#[pymethods]
impl PyLedger {
    /// An empty ledger of a new acquisition.
    #[new]
    fn new() -> PyLedger {
        PyLedger::from_inner(LossLedger::new())
    }

    /// Adds a loss of one stage and cause. `events` is an int (exact), `(lo, hi)` (`hi=None`: no upper bound) or
    /// `None` (unknown: at least 0). Records of one stage and cause add into one incident.
    #[pyo3(signature = (stage, cause, events=None, words=0, bytes=0, frames=0, packets=0, first_offset=None))]
    #[allow(clippy::too_many_arguments)]
    fn record(&self, stage: &str, cause: &str, events: Option<&Bound<'_, PyAny>>, words: u64, bytes: u64, frames: u64, packets: u64, first_offset: Option<u64>) -> PyResult<()> {
        let (s, c) = (stage_of(stage)?, cause_of(cause)?);
        let n = match events {
            Some(e) => count_arg(e)?,
            None => Count::at_least(Unit::Events, 0),
        };
        let mut l = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        l.record_frames(s, c, frames, words, bytes, n, first_offset);
        if packets > 0 {
            l.record_packets(s, c, packets, Count::exact(Unit::Events, 0));
        }
        Ok(())
    }

    /// Notes something that lost nothing but makes time suspect (a counted anomaly of one stage).
    fn anomaly(&self, stage: &str, name: &str, count: u64) -> PyResult<()> {
        let s = stage_of(stage)?;
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).anomaly(s, name, count);
        Ok(())
    }

    /// Per-cause records: every witness summed by stage and cause.
    #[getter]
    fn records(&self) -> Vec<PyLossRecord> {
        self.snapshot().records().iter().map(PyLossRecord::from_record).collect()
    }

    /// `(stage, name, count)` per anomaly.
    #[getter]
    fn anomalies(&self) -> Vec<(String, String, u64)> {
        self.snapshot().anomalies().into_iter().map(|(s, n, c)| (stage_name(s), n.to_string(), c)).collect()
    }

    #[getter]
    fn sites(&self) -> Vec<(String, String, (u64, u64), Option<(u64, u64)>)> {
        self.snapshot().sites().iter().map(|s| (stage_name(s.stage), s.name.to_string(), s.bytes, s.events)).collect()
    }

    #[getter]
    fn incidents(&self) -> Vec<PyIncident> {
        self.snapshot().incidents().iter().map(|i| PyIncident { i: i.clone() }).collect()
    }

    /// Pairs of incident ids (`"acq.branch.n"`) that may share events.
    #[getter]
    fn overlaps(&self) -> Vec<(String, String)> {
        self.snapshot().overlaps().into_iter().map(|(a, b)| (format!("{}.{}.{}", a.acq.get(), a.branch.0, a.n), format!("{}.{}.{}", b.acq.get(), b.branch.0, b.n))).collect()
    }

    /// Unique events lost over all incidents, as an interval.
    #[getter]
    fn events_lost(&self) -> Interval {
        Interval::from_count(self.snapshot().events_lost())
    }

    #[getter]
    fn is_clean(&self) -> bool {
        self.snapshot().is_clean()
    }

    #[getter]
    fn clean_except_declared(&self) -> bool {
        self.snapshot().is_clean_except_declared()
    }

    #[getter]
    fn is_declared(&self) -> bool {
        self.snapshot().is_declared()
    }

    #[getter]
    fn state(&self) -> &'static str {
        self.snapshot().state().as_str()
    }

    #[getter]
    fn notes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("json")?.call_method1("loads", (self.snapshot().to_json(),))?.call_method1("get", ("notes", PyList::empty(py)))
    }

    /// The acquisition id (below 2^63: a caller's durable id; at or above: minted in this process).
    #[getter]
    fn acquisition(&self) -> u64 {
        self.snapshot().acquisition().get()
    }

    /// Version 1 persistence: acquisition, incident and anomaly identities, witnesses, spans and overlaps.
    fn to_json(&self) -> String {
        persist(&self.snapshot()).to_string()
    }

    /// CLI-compatible aggregate summary, separate from identity-preserving persistence.
    fn summary_json(&self) -> String {
        self.snapshot().to_json()
    }

    /// Restores a versioned full ledger; rejects legacy summary-only JSON and unsupported versions.
    /// Version 1 files without `partition` use an empty partition (no declared disjointness);
    /// overlaps are recomputed from their witnesses rather than read as disjointness evidence.
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<PyLedger> {
        Ok(PyLedger::from_inner(ledger_from_json(text)?))
    }

    /// Writes `to_json()` to `path` with an atomic replacement.
    fn save(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        py.detach(|| crate::signals::run(|| -> PyResult<()> {
            use std::io::Write;
            crate::signals::checkpoint();
            let text = self.to_json();
            let (output, mut file) = crate::atomic::AtomicOutput::new(path).map_err(|e| crate::write_io_error(e, path))?;
            for block in text.as_bytes().chunks(65_536) {
                crate::signals::checkpoint();
                file.write_all(block).map_err(|e| crate::write_io_error(e, path))?;
            }
            output.commit(file).map_err(|e| crate::write_io_error(e, path))
        }))?
    }

    #[staticmethod]
    fn load(py: Python<'_>, path: &str) -> PyResult<PyLedger> {
        py.detach(|| crate::signals::run(|| -> PyResult<PyLedger> {
            use std::io::Read;
            let mut file = std::fs::File::open(path).map_err(|e| crate::read_io_error(e, path))?;
            let mut bytes = Vec::new();
            let mut block = [0u8; 65_536];
            loop {
                crate::signals::checkpoint();
                let read = file.read(&mut block).map_err(|e| crate::read_io_error(e, path))?;
                if read == 0 { break; }
                bytes.try_reserve(read).map_err(|error| pyo3::exceptions::PyMemoryError::new_err(error.to_string()))?;
                bytes.extend_from_slice(&block[..read]);
            }
            let text = String::from_utf8(bytes).map_err(|error| crate::read_error(error))?;
            let ledger = ledger_from_json(&text)?;
            crate::signals::checkpoint();
            Ok(PyLedger::from_inner(ledger))
        }))?
    }

    /// Combines views of one acquisition by incident identity (an incident in several views counts once). Raises
    /// `ValueError` when one id carries different contents in two views.
    #[staticmethod]
    fn union(ledgers: Vec<PyRef<'_, PyLedger>>) -> PyResult<PyLedger> {
        let snaps: Vec<LossLedger> = ledgers.iter().map(|l| l.snapshot()).collect();
        let refs: Vec<&LossLedger> = snaps.iter().collect();
        LossLedger::union(&refs).map(PyLedger::from_inner).map_err(|id| PyValueError::new_err(format!("incident {}.{}.{} has different contents in two views", id.acq.get(), id.branch.0, id.n)))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.cast::<PyLedger>() {
            Ok(o) => {
                let (a, b) = (self.snapshot(), o.get().snapshot());
                persist(&a) == persist(&b)
            }
            Err(_) => false,
        }
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        let f = py.get_type::<PyLedger>().getattr("from_json")?;
        Ok((f, (self.to_json(),)))
    }

    fn __repr__(&self) -> String {
        let l = self.snapshot();
        let lost = Interval::from_count(l.events_lost());
        format!("Ledger(clean={}, records={}, anomalies={}, events_lost={})", l.is_clean(), l.records().len(), l.anomalies().len(), lost.__repr__())
    }

    fn __len__(&self) -> usize {
        self.snapshot().incidents().len()
    }

    /// `to_json()` parsed into Python objects.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("json")?.call_method1("loads", (self.to_json(),))
    }

    /// The records as a list of dicts (stage, cause, counts), for printing.
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for r in self.snapshot().records() {
            let r = PyLossRecord::from_record(&r);
            let d = PyDict::new(py);
            d.set_item("stage", &r.stage)?;
            d.set_item("cause", &r.cause)?;
            d.set_item("events_lo", r.events.lo)?;
            d.set_item("events_hi", r.events.hi)?;
            d.set_item("words", r.words)?;
            d.set_item("bytes", r.bytes)?;
            out.append(d)?;
        }
        Ok(out)
    }
}

pub fn persist_json(l: &LossLedger) -> String {
    persist(l).to_string()
}

fn persist(l: &LossLedger) -> Value {
    unievent_open::loss_chain::persist(l)
}

pub use unievent_open::loss_chain::{find as chain_in, KEY as CHAIN_KEY};

/// The chain a writer persists: the upstream hops, then this hop's ledger when it records anything or extends a chain.
pub fn chain_json(upstream: Option<&str>, current: Option<&LossLedger>) -> PyResult<Option<String>> {
    unievent_open::loss_chain::extend(upstream, current).map_err(PyValueError::new_err)
}

pub fn chain_ledgers(text: Option<&str>) -> PyResult<Vec<PyLedger>> {
    let Some(t) = text else { return Ok(Vec::new()) };
    unievent_open::loss_chain::hops(t).map_err(PyValueError::new_err)?.iter().map(|h| ledger_from_json(&h["ledger"].to_string())
        .map_err(|e| PyValueError::new_err(format!("{CHAIN_KEY} hop {}: {e}", h["hop"]))).map(PyLedger::from_inner)).collect()
}

pub fn ledger_from_json(text: &str) -> PyResult<LossLedger> {
    fn field<T: serde::de::DeserializeOwned>(v: &Value, key: &str) -> PyResult<T> {
        serde_json::from_value(v.get(key).cloned().unwrap_or(Value::Null))
            .map_err(|e| PyValueError::new_err(format!("ledger JSON {key}: {e}")))
    }
    fn id(v: &Value) -> PyResult<IncidentId> {
        let (a,b,n): (u64,u32,u64) = field(v, "id")?;
        Ok(IncidentId { acq: AcquisitionId::restore(a), branch: BranchId(b), n })
    }
    let v: Value = serde_json::from_str(text).map_err(|e| PyValueError::new_err(format!("ledger JSON: {e}")))?;
    if v["schema"] != "event_vision_sdk.ledger" {
        return Err(PyValueError::new_err("ledger JSON requires the event_vision_sdk.ledger persistence schema (summary JSON is not persistence)"));
    }
    if v["version"] != 1 {
        return Err(PyValueError::new_err(format!("unsupported ledger JSON version {} (supported version 1)", v["version"])));
    }
    let mut incidents = Vec::new();
    for i in field::<Vec<Value>>(&v, "incidents")? {
        let mut witnesses = Vec::new();
        for w in field::<Vec<Value>>(&i, "witnesses")? {
            let r = &w["record"];
            let (lo, hi): (u64, Option<u64>) = field(r, "events")?;
            let events = match hi {
                Some(h) => Count::between(Unit::Events, lo, h).ok_or_else(|| PyValueError::new_err("ledger JSON invalid event interval"))?,
                None => Count::at_least(Unit::Events, lo),
            };
            let seq: Option<(u32,u64,u64,u64)> = field(&w, "seq")?;
            let ticks: Option<(u64,u64,u64)> = field(&w, "ticks")?;
            let poll: Option<(u32,u64,u64)> = field(&w, "poll")?;
            witnesses.push(Witness { record: LossRecord {
                stage: stage_of(&field::<String>(r,"stage")?)?, cause: cause_of(&field::<String>(r,"cause")?)?,
                frames: field(r,"frames")?, packets: field(r,"packets")?, words: field(r,"words")?,
                bytes: field(r,"bytes")?, events, first_offset: field(r,"first_offset")? },
                spans: Spans { seq: seq.map(|(s,b,start,end)| Scoped { scope: (StreamId(s),BootId(b)), start,end }),
                    ticks: ticks.map(|(e,start,end)| Scoped { scope: ClockEpochId(e),start,end }),
                    poll: poll.map(|(p,start,end)| Scoped { scope: PollerId(p),start,end }) } });
        }
        incidents.push(Incident { id: id(&i)?, witnesses });
    }
    let mut anomalies = Vec::new();
    for a in field::<Vec<Value>>(&v, "anomaly_records")? {
        anomalies.push((id(&a)?, stage_of(&field::<String>(&a,"stage")?)?,
            Arc::<str>::from(field::<String>(&a,"name")?), field(&a,"count")?));
    }
    // Missing in older v1 files: no declared disjointness, so derive conservative overlaps below.
    let mut partition = Vec::new();
    if v.get("partition").is_some() {
        for (a, b, n) in field::<Vec<(u64,u32,u64)>>(&v, "partition")? {
            partition.push(IncidentId { acq: AcquisitionId::restore(a), branch: BranchId(b), n });
        }
    }
    let mut declarations = Vec::new();
    if v.get("declarations").is_some() {
        for value in field::<Vec<Value>>(&v, "declarations")? {
            let declaration = match field::<String>(&value, "kind")?.as_str() {
                "stopping_bytes" => Declaration::StoppingBytes { max_bytes: field(&value, "max_bytes")? },
                "startup_boundary" => Declaration::StartupBoundary,
                "raw_eof" => Declaration::RawEof { payload_bytes: field(&value, "payload_bytes")? },
                "sender_scope" => Declaration::SenderScope,
                "dropped_column" => Declaration::DroppedColumn { name: Arc::<str>::from(field::<String>(&value, "name")?),
                    index: field(&value, "index")?, rows: field(&value, "rows")?, bytes: field(&value, "bytes")? },
                "sensor_filter" => Declaration::SensorFilter { pixels: field(&value, "pixels")? },
                kind => return Err(PyValueError::new_err(format!("ledger JSON unknown declaration {kind:?}"))),
            };
            declarations.push((id(&value)?, declaration));
        }
    }
    let mut notes = Vec::new();
    if v.get("notes").is_some() {
        for value in field::<Vec<Value>>(&v, "notes")? {
            notes.push(match field::<String>(&value, "kind")?.as_str() {
                "before_first_time_base" => {
                    let (lo, hi): (u64, Option<u64>) = field(&value, "events")?;
                    let events = match hi {
                        Some(h) => Count::between(Unit::Events, lo, h).ok_or_else(|| PyValueError::new_err("ledger JSON invalid note interval"))?,
                        None => Count::at_least(Unit::Events, lo),
                    };
                    Note::BeforeFirstTimeBase { words: field(&value, "words")?, events }
                }
                "end_recorded" => Note::EndRecorded { payload_bytes: field(&value, "payload_bytes")? },
                kind => return Err(PyValueError::new_err(format!("ledger JSON unknown note {kind:?}"))),
            });
        }
    }
    let l = LossLedger::restore_with_declarations(AcquisitionId::restore(field(&v,"acquisition")?),
        BranchId(field(&v,"branch")?),field(&v,"next")?,incidents,anomalies,partition,declarations).map_err(PyValueError::new_err)?.with_notes(notes);

    if v.get("partition").is_some() && persist(&l)["overlaps"] != v["overlaps"] {
        return Err(PyValueError::new_err("ledger JSON overlap mismatch"));
    }
    Ok(l)
}

#[cfg(test)]
mod persistence_tests {
    use super::*;
    use serde_json::json;

    fn disjoint_ledger() -> LossLedger {
        let mut ledger = LossLedger::new();
        ledger.record_disjoint(Stage::Decode, Cause::BeforeTimeBase, 5, 0, Count::exact(Unit::Events, 5), None);
        ledger.record_disjoint(Stage::Decode, Cause::ReservedWord, 7, 0, Count::exact(Unit::Events, 7), None);
        ledger
    }

    #[test]
    fn today_record_defaults_v1_without_partition() {
        Python::initialize();
        let original = disjoint_ledger();
        let mut value = persist(&original);
        value.as_object_mut().unwrap().remove("partition");
        let restored = ledger_from_json(&value.to_string()).map_err(|error| error.to_string());
        assert!(restored.is_ok(), "v1 missing partition must use the empty default: {restored:?}");
        let restored = restored.unwrap();
        assert_eq!(restored.incidents(), original.incidents());
        assert!(restored.partition_records().is_empty());
        assert_eq!(restored.overlaps().len(), 1);
        assert_eq!((restored.events_lost().lo(), restored.events_lost().hi()), (7, Some(12)));
    }

    #[test]
    fn today_record_defaults_future_ledger_version() {
        Python::initialize();
        let mut value = persist(&disjoint_ledger());
        value["version"] = json!(42);
        let result = ledger_from_json(&value.to_string()).map_err(|error| error.to_string());
        assert!(matches!(&result, Err(error) if error.contains("unsupported ledger JSON version 42")), "future version must be named: {result:?}");
    }

    #[test]
    fn timestamp_regression_json_roundtrip_preserves_unknown_events() {
        Python::initialize();
        let mut original = LossLedger::new();
        original.record(Stage::Decode, Cause::TimestampRegression, 0, 0, Count::at_least(Unit::Events, 0), None);
        let restored = ledger_from_json(&persist(&original).to_string()).unwrap();
        assert_eq!(restored.records(), original.records());
        assert_eq!((restored.events_lost().lo(), restored.events_lost().hi()), (0, None));
        assert!(!restored.is_clean());
    }

    #[test]
    fn explicit_partition_still_validates_overlaps() {
        Python::initialize();
        let mut value = persist(&disjoint_ledger());
        value["overlaps"] = json!([["1.0.1", "1.0.2"]]);
        let result = ledger_from_json(&value.to_string()).map_err(|error| error.to_string());
        assert!(matches!(&result, Err(error) if error == "ValueError: ledger JSON overlap mismatch"), "explicit partition must validate overlaps: {result:?}");
    }
}
