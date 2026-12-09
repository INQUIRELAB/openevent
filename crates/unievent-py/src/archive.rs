//! The MCAP archive (profile `event_vision_sdk` v1): reading it back as a chunk source, writing one from a RAW file or
//! from events, and `inspect`.

use crate::buf::ChunkData;
use crate::events::{event_slice, soa_ref, to_events};
use crate::reader::{read_err, Info};
use crate::sinks::{OutSink, Trig};
use crate::source::ChunkSource;
use pyo3::exceptions::{PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use unievent_contract::{
    Acquisition, BackendContract, Boundary, ClockContract, Coverage, Entries, Extension, Extensions, Identity, Integrity, Observation, Packet,
    Preservation, Record, Resources, StreamTail as Tail,
};
use unievent_core::count::{Count, Unit};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, Geometry, StreamId};
use unievent_evidence::{Cause, LossLedger, Stage};
use unievent_open::archive::{events_per_byte, record_sequence_gap, record_unread, Lane};
use crate::interruptible_encode::encode_evt21;
use unievent_evt::{Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_raw::RawHeader;
use unievent_record::{recover, summary_index, Body, CloseReason, DecodeBudget, DurabilityLabel, Level, Mode, Probe, ReadError as RecErr, Rec, Recorder, Recovery, Settings, Stop, StorageDecl, Streaming, SummaryIndex};

fn mode_of(s: &str) -> PyResult<Mode> {
    match s {
        "strict" => Ok(Mode::Strict),
        "point_in_time" | "default" | "verify_streaming" => Ok(Mode::PointInTime),
        "salvage" => Ok(Mode::Salvage),
        o => Err(PyValueError::new_err(format!("mode must be 'strict', 'point_in_time', 'verify_streaming' or 'salvage', not '{o}'"))),
    }
}

/// `verify_streaming`: the point-in-time read, checked as it streams; the header's records, closed and complete wait
/// for the end, and the ledger claims nothing complete before it.
fn streaming(mode: &str) -> bool {
    mode == "verify_streaming"
}

fn rec_err(e: RecErr) -> String {
    match e {
        RecErr::Profile => "not an MCAP file of profile 'event_vision_sdk' v1".into(),
        RecErr::Strict { offset, what } => format!("strict read failed at byte {offset}: {what}"),
        RecErr::Budget { offset, need } => format!("record at byte {offset} needs {need} bytes past the decode budget"),
        RecErr::Version(u) => format!("{u} at byte {}", u.offset),
        other => format!("archive read failed: {other:?}"),
    }
}

fn format_of(name: &str) -> Option<EvtFormat> {
    match name {
        "EVT21" => Some(EvtFormat::Evt21),
        "EVT2" => Some(EvtFormat::Evt2),
        "EVT3" => Some(EvtFormat::Evt3),
        _ => None,
    }
}

fn sensor_geometry(sensor: &str) -> Option<(u16, u16)> {
    match sensor {
        s if s.eq_ignore_ascii_case("GenX320") => Some((320, 320)),
        _ => None,
    }
}

/// The first declared source among returned records: (stream, boot, sensor, format).
fn first_source(records: &[Rec]) -> Option<(u32, u64, String, String)> {
    records.iter().find_map(|rec| match &rec.body {
        Body::Meta { name, map } if name == "event_vision_sdk.source" => {
            let decl: serde_json::Value = serde_json::from_str(map.get("declaration")?).ok()?;
            Some((map.get("stream")?.parse().ok()?, map.get("boot")?.parse().ok()?, decl.get("sensor")?.as_str()?.to_string(), decl.get("format")?.as_str()?.to_string()))
        }
        _ => None,
    })
}

fn no_source(path: &str, r: &Recovery) -> String {
    match r.unsupported {
        Some(u) => format!("{path}: {u} at byte {}; the archive declares no source this reader can read", u.offset),
        None => format!("{path}: the archive declares no source"),
    }
}

pub fn check_mode(s: &str) -> PyResult<()> {
    mode_of(s).map(|_| ())
}

pub type Probed = Arc<Mutex<Option<(Vec<u8>, Recovery)>>>;

/// Default `archive_cache_bytes`: the most an open archive keeps (file bytes plus what its recovery retains) for
/// its first stream or read.
pub const CACHE_BYTES: u64 = 128 << 20;

/// Pulls records until the first declared source; the records pulled, or the settled read's error when none.
fn until_source(path: &str, live: &mut Option<Streaming>) -> Result<(Vec<Rec>, (u32, u64, String, String)), String> {
    let err = |e| format!("{path}: {}", rec_err(e));
    let mut held = Vec::new();
    loop {
        if let Some(found) = first_source(&held) {
            return Ok((held, found));
        }
        match live.as_mut().expect("streaming read").pull().map_err(err)? {
            Some(r) => held.push(r),
            None => return Err(no_source(path, &live.take().expect("streaming read").finish(held).map_err(err)?)),
        }
    }
}

pub fn probe_info(path: &str, info: &mut Info, mode: &str, cache: u64) -> Result<(), String> {
    let m = mode_of(mode).map_err(|e| e.to_string())?;
    let bytes = std::fs::read(path).map_err(|e| crate::io_message(e, path))?;
    if streaming(mode) {
        let mut live = Some(Streaming::new(bytes, DecodeBudget::DEFAULT).map_err(|e| format!("{path}: {}", rec_err(e)))?);
        let (_, (stream, boot, sensor, format)) = until_source(path, &mut live)?;
        let rid = live.as_ref().map_or([0; 16], Streaming::recording_id);
        info.format = "MCAP".into();
        info.geometry = sensor_geometry(&sensor);
        info.header = vec![
            ("recording_id".into(), rid.iter().map(|b| format!("{b:02x}")).collect()),
            ("sensor".into(), sensor),
            ("payload_format".into(), format),
            ("stream".into(), stream.to_string()),
            ("boot".into(), boot.to_string()),
            ("records".into(), "pending".into()),
            ("closed".into(), "pending".into()),
            ("complete".into(), "pending".into()),
        ];
        return Ok(());
    }
    let r = recover(&bytes, m, &[], &[]).map_err(|e| format!("{path}: {}", rec_err(e)))?;
    let (stream, boot, sensor, format) = first_source(&r.records).ok_or_else(|| no_source(path, &r))?;
    info.format = "MCAP".into();
    info.geometry = sensor_geometry(&sensor);
    info.header = vec![
        ("recording_id".into(), r.recording_id.iter().map(|b| format!("{b:02x}")).collect()),
        ("sensor".into(), sensor),
        ("payload_format".into(), format),
        ("stream".into(), stream.to_string()),
        ("boot".into(), boot.to_string()),
        ("records".into(), r.records.len().to_string()),
        ("closed".into(), r.closed.to_string()),
        ("complete".into(), (r.closed && r.boots.iter().all(|b| b.uncertain.is_none())).to_string()),
    ];
    if (bytes.len() as u64).saturating_add(r.retained) <= cache {
        info.archive = Some(Arc::new(Mutex::new(Some((bytes, r)))));
    }
    Ok(())
}

/// Reads the file again. The kept recovery is returned only when every byte equals the kept bytes, compared one
/// buffer at a time; otherwise the kept buffer becomes the fresh copy, so the file is never held twice.
fn reread(path: &str, held: Option<(Vec<u8>, Recovery)>) -> io::Result<(u64, Result<Recovery, Vec<u8>>)> {
    let Some((mut kept, r)) = held else {
        let bytes = std::fs::read(path)?;
        return Ok((bytes.len() as u64, Err(bytes)));
    };
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    let mut at = 0;
    loop {
        let n = match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if kept.get(at..at + n) != Some(&buf[..n]) {
            kept.truncate(at);
            kept.extend_from_slice(&buf[..n]);
            f.read_to_end(&mut kept)?;
            return Ok((kept.len() as u64, Err(kept)));
        }
        at += n;
    }
    if at != kept.len() {
        kept.truncate(at);
        return Ok((at as u64, Err(kept)));
    }
    Ok((at as u64, Ok(r)))
}

pub fn source<O: OutSink>(path: &str, geometry: (u16, u16), tb: TimeBase, mode: &str, probed: Option<&Probed>) -> Result<Box<dyn ChunkSource>, String> {
    let m = mode_of(mode).map_err(|e| e.to_string())?;
    if streaming(mode) {
        let bytes = std::fs::read(path).map_err(|e| crate::io_message(e, path))?;
        let len = bytes.len() as u64;
        let mut live = Some(Streaming::new(bytes, DecodeBudget::DEFAULT).map_err(|e| format!("{path}: {}", rec_err(e)))?);
        let (held, found) = until_source(path, &mut live)?;
        let src = archive_src::<O>(path, geometry, tb, Recovery::unsettled(held), found, len)?;
        return Ok(Box::new(LiveSrc { live, src, path: path.to_string() }));
    }
    let held = probed.and_then(|p| p.lock().unwrap_or_else(|e| e.into_inner()).take());
    let (len, got) = reread(path, held).map_err(|e| crate::io_message(e, path))?;
    let rec = match got {
        Ok(r) => r,
        Err(bytes) => recover(&bytes, m, &[], &[]).map_err(|e| format!("{path}: {}", rec_err(e)))?,
    };
    let found = first_source(&rec.records).ok_or_else(|| no_source(path, &rec))?;
    Ok(Box::new(archive_src::<O>(path, geometry, tb, rec, found, len)?))
}

fn archive_src<O: OutSink>(path: &str, geometry: (u16, u16), tb: TimeBase, rec: Recovery, found: (u32, u64, String, String), len: u64) -> Result<ArchiveSrc<O>, String> {
    let (stream, boot, sensor, format) = found;
    let fmt = format_of(&format).ok_or_else(|| format!("{path}: payload format '{format}' is not an EVT format"))?;
    let g = sensor_geometry(&sensor).unwrap_or(geometry);
    Ok(ArchiveSrc::<O> {
        out: O::create(g, 1 << 16),
        rec,
        idx: 0,
        lane: Lane::new(fmt, Geometry::new(g.0, g.1), tb),
        stream,
        boot,
        lost_packets: 0,
        refused: 0,
        other_boots: 0,
        raw_bytes: 0,
        file_len: len,
        trig: Vec::new(),
        finished: false,
        per_ord: BTreeMap::new(),
        index: File::open(path).ok().and_then(|mut f| summary_index(&mut f)),
        density: events_per_byte(fmt),
    })
}

/// A `verify_streaming` source: an [`ArchiveSrc`] whose records arrive from the walk as the consumer asks for
/// chunks, cut into the same chunks; its recovery claims nothing until the walk ends and the read settles.
struct LiveSrc<O: OutSink> {
    live: Option<Streaming>,
    src: ArchiveSrc<O>,
    path: String,
}

impl<O: OutSink> LiveSrc<O> {
    /// One more record for the source; false once the read has settled into its recovery.
    fn more(&mut self) -> Result<bool, String> {
        let Some(live) = self.live.as_mut() else { return Ok(false) };
        let err = |e| format!("{}: {}", self.path, rec_err(e));
        match live.pull().map_err(err)? {
            Some(r) => {
                self.src.rec.records.push(r);
                Ok(true)
            }
            None => {
                let records = std::mem::take(&mut self.src.rec.records);
                self.src.rec = self.live.take().expect("streaming read").finish(records).map_err(err)?;
                Ok(false)
            }
        }
    }
}

impl<O: OutSink> ChunkSource for LiveSrc<O> {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        loop {
            if self.src.idx >= self.src.rec.records.len() && !self.more()? {
                return self.src.next();
            }
            while self.src.out.count() < TARGET {
                if self.src.idx < self.src.rec.records.len() {
                    let k = self.src.idx;
                    self.src.idx += 1;
                    self.src.feed(k);
                } else if !self.more()? {
                    break;
                }
            }
            self.src.trig.extend(self.src.out.drain_triggers());
            if self.src.out.count() > 0 {
                return Ok(Some(self.src.out.take(TARGET + TARGET / 4)));
            }
        }
    }
    fn ledger(&self) -> Option<LossLedger> {
        self.src.ledger()
    }
    fn bytes_read(&self) -> u64 {
        self.src.bytes_read()
    }
    fn take_triggers(&mut self) -> Vec<Trig> {
        self.src.take_triggers()
    }
}

struct ArchiveSrc<O: OutSink> {
    out: O,
    rec: Recovery,
    idx: usize,
    lane: Lane,
    stream: u32,
    boot: u64,
    lost_packets: u64,
    refused: u64,
    other_boots: u64,
    raw_bytes: u64,
    file_len: u64,
    trig: Vec<Trig>,
    finished: bool,
    per_ord: BTreeMap<u64, u64>,
    index: Option<SummaryIndex>,
    density: (u64, u64),
}

const TARGET: usize = 1 << 16;

impl<O: OutSink> ArchiveSrc<O> {
    fn feed(&mut self, k: usize) {
        let rec = &self.rec.records[k];
        match &rec.body {
            Body::Packet { stream, boot, bytes, .. } => {
                if (*stream, *boot) != (self.stream, self.boot) {
                    self.other_boots += 1;
                    return;
                }
                let Ok(p) = Packet::decode_trusted(bytes) else { return };
                self.lost_packets += self.lane.admit(&p);
                let before = self.out.count();
                match p.record {
                    Record::RawPacket(payload) => {
                        self.raw_bytes += payload.len() as u64;
                        self.lane.decoder.decode(payload, &mut self.out);
                    }
                    Record::Decoded(e) => {
                        for ev in e.iter() {
                            self.out.cd(ev.x, ev.y, ev.p as u8, ev.t);
                        }
                        self.out.flush();
                    }
                    Record::Trigger(t) => {
                        for tr in t.iter() {
                            self.out.trigger(tr.t as i64, tr.id, tr.value);
                        }
                    }
                    _ => {}
                }
                self.per_ord.insert(rec.ord, self.out.count().saturating_sub(before) as u64);
            }
            Body::Refused { .. } => self.refused += 1,
            _ => {}
        }
    }

    fn build_ledger(&self) -> LossLedger {
        let mut l = LossLedger::new();
        l.add_decoder(self.lane.decoder.counters(), self.lane.evt3);
        record_sequence_gap(&mut l, self.lost_packets);
        if self.refused > 0 {
            l.record_frames(Stage::Io, Cause::CorruptPacket, self.refused, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        let holes: u64 = self.rec.holes.iter().map(|(a, b)| b - a).sum();
        if holes > 0 {
            l.record(Stage::Io, Cause::CorruptPacket, 0, holes, Count::at_least(Unit::Events, 0), None);
        }
        let left = self.file_len.saturating_sub(self.rec.end_offset);
        if let Some(u) = self.rec.unsupported {
            l.record(Stage::Io, Cause::UnsupportedEventClass, 0, left, Count::at_least(Unit::Events, 0), Some(u.offset));
            l.anomaly(Stage::Io, u.to_string(), 1);
        } else if self.rec.stop != Stop::End {
            match &self.index {
                Some(index) => record_unread(&mut l, index, &self.rec, left, self.density),
                None => l.record(Stage::Io, Cause::TruncatedStream, 0, left, Count::at_least(Unit::Events, 0), Some(self.rec.end_offset)),
            }
        }
        for b in &self.rec.boots {
            if let Some(c) = &b.uncertain {
                // the archive cannot vouch for the end of this boot
                l.record(Stage::Io, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None);
                l.anomaly(Stage::Io, "boot_uncertain", 1);
                let _ = c;
            }
        }
        let tail_indexed = self.index.is_some() && self.rec.unsupported.is_none() && self.rec.stop != Stop::End;
        if !self.rec.closed && !tail_indexed {
            l.record(Stage::Io, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        l.anomaly(Stage::Io, "other_boots_skipped", self.other_boots);
        for d in &self.rec.duplicates {
            let events = d.ords.iter().filter_map(|o| self.per_ord.get(o)).sum();
            l.anomaly(Stage::Io, format!("duplicate_chunk_at_{}_events", d.offset), events);
        }
        l.anomaly(Stage::Io, "duplicate_chunks_skipped", self.rec.duplicates.len() as u64);
        l
    }
}

impl<O: OutSink> ChunkSource for ArchiveSrc<O> {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        loop {
            if self.idx >= self.rec.records.len() {
                if !self.finished {
                    self.finished = true;
                    self.lane.decoder.finish(&mut self.out);
                    self.trig.extend(self.out.drain_triggers());
                    if self.out.count() > 0 {
                        return Ok(Some(self.out.take(0)));
                    }
                }
                return Ok(None);
            }
            while self.idx < self.rec.records.len() && self.out.count() < TARGET {
                let k = self.idx;
                self.idx += 1;
                self.feed(k);
            }
            self.trig.extend(self.out.drain_triggers());
            if self.out.count() > 0 {
                return Ok(Some(self.out.take(TARGET + TARGET / 4)));
            }
        }
    }
    fn ledger(&self) -> Option<LossLedger> {
        Some(self.build_ledger())
    }
    fn bytes_read(&self) -> u64 {
        self.raw_bytes
    }
    fn take_triggers(&mut self) -> Vec<Trig> {
        std::mem::take(&mut self.trig)
    }
}

// ---- inspect ----

/// What an archive holds and how far it can be trusted: recording id, boots, durability, holes, record counts.
#[pyfunction]
#[pyo3(name = "inspect", signature = (path, mode="point_in_time"))]
pub fn archive_inspect<'py>(py: Python<'py>, path: &str, mode: &str) -> PyResult<Bound<'py, PyDict>> {
    let m = mode_of(mode)?;
    let p = path.to_string();
    let (r, len) = py
        .detach(move || -> Result<(Recovery, u64), String> {
            let bytes = std::fs::read(&p).map_err(|e| crate::io_message(e, &p))?;
            let len = bytes.len() as u64;
            recover(&bytes, m, &[], &[]).map(|r| (r, len)).map_err(|e| format!("{p}: {}", rec_err(e)))
        })
        .map_err(read_err)?;
    let d = PyDict::new(py);
    d.set_item("recording_id", r.recording_id.iter().map(|b| format!("{b:02x}")).collect::<String>())?;
    d.set_item("records", r.records.len())?;
    d.set_item("ordered_through", r.k)?;
    d.set_item("closed", r.closed)?;
    d.set_item("stop", format!("{:?}", r.stop))?;
    d.set_item("end_offset", r.end_offset)?;
    d.set_item("file_bytes", len)?;
    d.set_item(
        "durability",
        match &r.durability {
            DurabilityLabel::None => "none".to_string(),
            DurabilityLabel::Covered => "covered".to_string(),
            DurabilityLabel::AcknowledgedMissing { first_absent, sync_index } => format!("acknowledged_missing(first_absent={first_absent}, sync_index={sync_index})"),
        },
    )?;
    d.set_item("holes", r.holes.clone())?;
    d.set_item("over_budget", r.over_budget.clone())?;
    let boots = PyList::empty(py);
    for b in &r.boots {
        let e = PyDict::new(py);
        e.set_item("stream", b.stream)?;
        e.set_item("boot", b.boot)?;
        e.set_item("uncertain", b.uncertain.as_ref().map(|c| format!("{c:?}")))?;
        e.set_item("last_ord", b.last_ord)?;
        e.set_item("last_seq", b.last_seq.clone())?;
        boots.append(e)?;
    }
    d.set_item("boots", boots)?;
    let mut lanes: BTreeMap<String, u64> = BTreeMap::new();
    let (mut packets, mut raw_bytes) = (0u64, 0u64);
    for rec in &r.records {
        *lanes.entry(rec.topic.clone()).or_default() += 1;
        if let Body::Packet { bytes, .. } = &rec.body {
            packets += 1;
            if let Ok(Packet { record: Record::RawPacket(p), .. }) = Packet::decode(bytes) {
                raw_bytes += p.len() as u64;
            }
        }
    }
    d.set_item("packets", packets)?;
    d.set_item("raw_payload_bytes", raw_bytes)?;
    d.set_item("topics", lanes)?;
    if let Some((stream, boot, sensor, format)) = first_source(&r.records) {
        d.set_item("source", (stream, boot, sensor, format))?;
    }
    let kept = r.records.iter().find_map(|rec| match &rec.body {
        Body::Json { t, value } if t == "contracts" => Some(value["report"].to_string()),
        _ => None,
    });
    if let Some(kept) = kept {
        d.set_item("contracts", kept)?;
    }
    Ok(d)
}

// ---- writing ----

struct NullProbe;

impl Probe for NullProbe {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration {
        std::time::Duration::from_nanos(1)
    }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> {
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn contract<'a>(sensor: &'a str, format: &'a str, max_packet: u32) -> BackendContract<'a> {
    BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(1), sensor, serial: None, versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format, preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: None, scratch: &[], bus: "file", memory: "owned", max_packet },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    }
}

fn wire(d: &BackendContract, seq: u64, record: Record, extensions: &[Extension]) -> Result<Vec<u8>, String> {
    let p = Packet {
        stream: d.identity.stream,
        boot: d.identity.boot,
        contract: d.digest(),
        seq,
        clock_epoch: ClockEpochId(0),
        tick_hz: 0,
        ticks: None,
        config: ConfigRef::Transition(ConfigEpochId(0)),
        coverage: Coverage::Packet,
        evidence: Entries::from(&[][..]),
        extensions: Extensions::from(extensions),
        record,
    };
    let need = match p.encode(&mut []) {
        Err(unievent_contract::WireError::TooShort { needed }) => needed,
        Err(e) => return Err(format!("packet: {e:?}")),
        Ok(_) => 0,
    };
    let mut out = Vec::new();
    out.try_reserve_exact(need).map_err(crate::io_error::memory_message)?;
    out.resize(need, 0);
    let n = p.encode(&mut out).map_err(|e| format!("packet: {e:?}"))?;
    out.truncate(n);
    Ok(out)
}

fn record_error(error: unievent_record::RecordError, path: &str) -> String {
    match error {
        unievent_record::RecordError::Io(error) => crate::io_message(error, path),
        other => format!("{path}: {other:?}"),
    }
}

fn now_ns() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// Writes `payload_chunks` (word-aligned pieces of one byte stream in `format`) as an archive.
fn write_archive(path: &str, sensor: &str, format: &str, packet_bytes: usize, zstd_level: i32, rid: [u8; 16], level: Level, chunk_raw_bytes: u64, tail: Tail, contracts: Option<String>, mut next: impl FnMut(&mut Vec<u8>) -> Result<bool, String>) -> Result<(u64, u64, u64), String> {
    #[cfg(feature = "test-seams")]
    let _runtime = unievent_record::seam::deterministic();
    let max_packet = packet_bytes.checked_add(4096).and_then(|n| u32::try_from(n).ok()).ok_or_else(|| "packet_bytes exceeds the archive wire limit".to_string())?;
    let d = contract(sensor, format, max_packet);
    let t0 = now_ns();
    let settings = Settings { level, chunk_raw_bytes, zstd_level, storage: StorageDecl { probe_bytes: 64 << 10, ..StorageDecl::default() }, ..Settings::default() };
    let (output, file) = crate::atomic::AtomicOutput::new(path).map_err(|e| crate::io_message(e, path))?;
    let mut rec = Recorder::open(file, settings, &mut NullProbe, rid, t0, 1).map_err(|e| match e { unievent_record::OpenError::Io(error) => crate::io_message(error, path), other => format!("{path}: open: {other:?}") })?;
    rec.source(&d, t0 + 1).map_err(|e| crate::io_message(e, path))?;
    if let Some(report) = contracts {
        let report: serde_json::Value = serde_json::from_str(&report).map_err(|e| format!("contracts: {e}"))?;
        rec.contracts(d.identity.stream.0, d.identity.boot.0, report, t0 + 1).map_err(|e| crate::io_message(e, path))?;
    }
    let (mut seq, mut offset, mut clock) = (0u64, 0u64, t0 + 2);
    let mut buf = Vec::new();
    buf.try_reserve_exact(packet_bytes).map_err(crate::io_error::memory_message)?;
    loop {
        crate::signals::checkpoint();
        buf.clear();
        let more = next(&mut buf)?;
        if !buf.is_empty() {
            seq += 1;
            let off = offset.to_le_bytes();
            let w = wire(&d, seq, Record::RawPacket(&buf), &[Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &off }])?;
            clock += 1000;
            rec.packet(&w, clock).map_err(|e| record_error(e, path))?;
            offset += buf.len() as u64;
        }
        if !more {
            break;
        }
    }
    let end = wire(&d, seq + 1, Record::End { last_committed_seq: seq, tail }, &[])?;
    clock += 1000;
    rec.packet(&end, clock).map_err(|e| record_error(e, path))?;
    let (file, _state) = rec.close(CloseReason::SourceEnd, clock + 1000).map_err(|e| crate::io_message(e, path))?;
    let bytes = file.metadata().map_err(|e| crate::io_message(e, path))?.len();
    output.commit(file).map_err(|e| crate::io_message(e, path))?;
    Ok((seq, offset, bytes))
}

/// Writes an MCAP archive (profile `event_vision_sdk` v1): the sensor words as RawPackets, XDC1-coded for EVT 2.1 (zstd
/// for the other formats), a CRC on every record, and an End record. RAW files retain an uncertain source tail:
/// successfully archiving their bytes cannot establish whether acquisition ended before the file was cut.
///
/// `source` is the path of a RAW file (its payload is packetized without decoding, so the archive keeps the
/// recorded bytes exactly) or an `Events` / structured array (encoded as EVT 2.1 first; give `geometry` for bare
/// arrays). Returns a dict: `packets`, `payload_bytes`, `file_bytes`, `ratio` (file bytes over payload bytes).
///
/// `sync="chunk"` (default) syncs the file after every chunk of `chunk_bytes` raw bytes, so an archive cut by a
/// crash or a full disk reads back up to its last sync (`archive_mode="point_in_time"`); `sync="close"` syncs only
/// when the archive is closed, which is faster and leaves a cut file with no durable point.
#[pyfunction]
#[pyo3(name = "write", signature = (path, source, *, packet_bytes=65_536, zstd_level=3, recording_id=None, sensor=None, geometry=None, sync="chunk", chunk_bytes=4_194_304, contracts=None))]
#[allow(clippy::too_many_arguments)]
pub fn archive_write<'py>(py: Python<'py>, path: &str, source: &Bound<'py, PyAny>, packet_bytes: usize, zstd_level: i32, recording_id: Option<Vec<u8>>, sensor: Option<&str>, geometry: Option<(u16, u16)>, sync: &str, chunk_bytes: u64, contracts: Option<String>) -> PyResult<Bound<'py, PyDict>> {
    if packet_bytes.checked_add(4096).and_then(|n| u32::try_from(n).ok()).is_none() {
        return Err(PyValueError::new_err("packet_bytes must be at most 4294963199 (the archive wire limit)"));
    }
    if packet_bytes < 64 {
        return Err(PyValueError::new_err("packet_bytes must be at least 64"));
    }
    if chunk_bytes < 1024 {
        return Err(PyValueError::new_err("chunk_bytes must be at least 1024"));
    }
    let level = match sync {
        "chunk" => Level::Chunk,
        "close" => Level::Close,
        o => return Err(PyValueError::new_err(format!("sync must be 'chunk' or 'close', not '{o}'"))),
    };
    let rid: [u8; 16] = match recording_id {
        Some(v) => v.try_into().map_err(|_| PyValueError::new_err("recording_id must be 16 bytes"))?,
        None => {
            let mut r = [0u8; 16];
            let t = now_ns();
            r[..8].copy_from_slice(&t.to_le_bytes());
            r[8..].copy_from_slice(&(std::process::id() as u64 ^ t.rotate_left(17)).to_le_bytes());
            r
        }
    };
    let out = path.to_string();
    let (packets, payload, file_bytes) = if let Ok(src) = source.extract::<String>() {
        let sensor = sensor.map(str::to_string);
        py.detach(move || crate::signals::run(|| -> PyResult<(u64, u64, u64)> {
            let f = File::open(&src).map_err(|e| read_err(crate::io_message(e, &src)))?;
            let mut br = BufReader::new(f);
            let h = RawHeader::read(&mut br).map_err(|e| read_err(crate::io_message(e, &src)))?;
            let spec = h.format_spec().map_err(|e| read_err(crate::io_message(e, &src)))?;
            if spec.word_order == WordOrder::Legacy {
                return Err(PyValueError::new_err(format!("{src}: the RAW file declares the legacy word order; the archive declaration has no field for word order, so the file is refused instead of being archived as native order")));
            }
            let word = spec.format.word_bytes();
            let fmt = spec.format.header_name();
            let sensor = sensor.or_else(|| h.get("sensor_name").map(str::to_string)).unwrap_or_else(|| "unknown".into());
            let piece = (packet_bytes / word).max(1) * word;
            let mut reading_failed = false;
            let result = write_archive(&out, &sensor, fmt, piece, zstd_level, rid, level, chunk_bytes, Tail::Uncertain(Count::at_least(Unit::Events, 0)), contracts, |buf| {
                while buf.len() < piece {
                    crate::signals::checkpoint();
                    buf.resize((buf.len() + 65_536).min(piece), 0);
                }
                let mut n = 0;
                while n < piece {
                    crate::signals::checkpoint();
                    let end = (n + 65_536).min(piece);
                    let k = br.read(&mut buf[n..end]).map_err(|e| { reading_failed = true; crate::io_message(e, &src) })?;
                    if k == 0 {
                        break;
                    }
                    n += k;
                }
                buf.truncate(n);
                Ok(n == piece)
            });
            result.map_err(|e| if reading_failed { read_err(e) } else { crate::write_error(e) })
        }))??
    } else {
        let ev = to_events(py, source, geometry)?;
        let ev = ev.bind(py).get();
        ev.microseconds("archiving events")?;
        let g = ev.geometry;
        let soa = ev.soa_py(py)?;
        let payload = {
            let r = soa_ref(&soa);
            let sl = event_slice(&r, g);
            py.detach(|| crate::signals::run(|| encode_evt21(&sl, WordOrder::Native)))?.map_err(|e| PyValueError::new_err(format!("EVT 2.1 encode: {e:?}")))?
        };
        let sensor = sensor.map(str::to_string).unwrap_or_else(|| if g == (320, 320) { "GenX320".into() } else { "unknown".into() });
        py.detach(move || crate::signals::run(|| {
            let piece = (packet_bytes / 8).max(1) * 8;
            let mut pos = 0usize;
            let first = payload.get(..8).map_or(0, |w| u64::from_le_bytes(w.try_into().unwrap_or([0; 8])));
            let mut lead = first >> 60 == 0x8 && first >> 32 & 0x0FFF_FFFF != 0;
            write_archive(&out, &sensor, "EVT21", piece, zstd_level, rid, level, chunk_bytes, Tail::Complete, contracts, |buf| {
                if std::mem::take(&mut lead) {
                    buf.extend_from_slice(&(0x8u64 << 60).to_le_bytes());
                }
                let n = (piece - buf.len()).min(payload.len() - pos);
                buf.extend_from_slice(&payload[pos..pos + n]);
                pos += n;
                Ok(pos < payload.len())
            })
        }))?
        .map_err(crate::write_error)?
    };
    let d = PyDict::new(py);
    d.set_item("packets", packets)?;
    d.set_item("payload_bytes", payload)?;
    d.set_item("file_bytes", file_bytes)?;
    d.set_item("ratio", if payload > 0 { file_bytes as f64 / payload as f64 } else { f64::NAN })?;
    Ok(d)
}


#[cfg(test)]
mod version_tests {
    use super::*;
    use crate::sinks::AosOut;

    fn evt21_words() -> Vec<u8> {
        let mut w = Vec::new();
        for i in 0..16_384u64 {
            if i % 64 == 0 {
                w.push(8u64 << 60 | (i / 64) << 32);
            }
            w.push((i & 1) << 60 | (i % 64) << 54 | (i * 7 % 320) << 43 | (i * 13 % 320) << 32 | 1 << (i % 32));
        }
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn today_an_archive_newer_than_the_reader_is_named_in_the_ledger() {
        let path = std::env::temp_dir().join(format!("event-vision-sdk-py-archive-version-{}.mcap", std::process::id()));
        let p = path.to_str().unwrap();
        let mut payload = Some(evt21_words());
        write_archive(p, "GenX320", "EVT21", 65_536, 3, [7; 16], Level::Chunk, 1 << 16, Tail::Complete, None, |buf| {
            buf.extend(payload.take().unwrap_or_default());
            Ok(false)
        })
        .unwrap();
        let was = unievent_codec::set_supported_version(1);
        let read = source::<AosOut>(p, (320, 320), TimeBase::FirstTimeHigh, "point_in_time", None).map(|mut s| {
            while s.next().unwrap().is_some() {}
            s.ledger().unwrap().to_json()
        });
        unievent_codec::set_supported_version(was);
        std::fs::remove_file(&path).unwrap();
        let want = "unsupported archive version 2 (this reader supports up to 1)";
        let named = match &read {
            Ok(json) => json.contains(want) && !json.contains("TruncatedStream"),
            Err(e) => e.contains(want),
        };
        assert!(named, "UNSUPPORTED_VERSION_IN_PYTHON_LEDGER: {read:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::AosOut;
    use unievent_contract::Progress;

    fn words(w: &[u64]) -> Vec<u8> {
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn archive_with_a_counted_heartbeat(path: &std::path::Path) {
        let d = contract("GenX320", "EVT21", 1 << 16);
        let settings = Settings { level: Level::Close, storage: StorageDecl { probe_bytes: 64 << 10, ..StorageDecl::default() }, ..Settings::default() };
        let mut rec = Recorder::open(Vec::new(), settings, &mut NullProbe, [7; 16], 0, 1).unwrap();
        rec.source(&d, 1).unwrap();
        let first = words(&[0x8000_0001_0000_0000, 0x0000_0001_0000_0001]);
        let second = words(&[0x0000_0002_0000_0001, 0x0000_0003_0000_0001]);
        let note = 9u64.to_le_bytes();
        let packets = [
            wire(&d, 1, Record::RawPacket(&first), &[]).unwrap(),
            wire(&d, 2, Record::Progress(Progress::Heartbeat), &[Extension { kind: 0x4242, critical: false, body: &note }]).unwrap(),
            wire(&d, 3, Record::RawPacket(&second), &[]).unwrap(),
            wire(&d, 4, Record::End { last_committed_seq: 3, tail: Tail::Complete }, &[]).unwrap(),
        ];
        for (k, p) in packets.iter().enumerate() {
            rec.packet(p, 1000 * (k as u64 + 2)).unwrap();
        }
        let (bytes, _) = rec.close(CloseReason::SourceEnd, 10_000).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn today_a_counted_control_record_between_raw_packets_is_no_gap() {
        let dir = std::env::temp_dir().join(format!("event-vision-sdk-archive-control-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("control.mcap");
        archive_with_a_counted_heartbeat(&path);
        let p = path.to_str().unwrap();
        let mut src = source::<AosOut>(p, (320, 320), TimeBase::Absolute, "point_in_time", None).unwrap();
        let mut events = 0;
        while let Some(c) = src.next().unwrap() {
            events += c.len();
        }
        let gaps = src.final_ledger().unwrap().records().iter().filter(|r| r.cause == Cause::SequenceGap).count();
        let mut open = 0;
        let summary = unievent_open::archive::decode(p, None, TimeBase::Absolute, unievent_open::archive::MEMORY_BUDGET, &mut unievent_core::Each(|_, _, _, _| open += 1)).unwrap();
        let open_gaps = summary.ledger.records().iter().filter(|r| r.cause == Cause::SequenceGap).count();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!((events, gaps) == (3, 0) && (open, open_gaps) == (3, 0), "ARCHIVE_REPLAY_MUST_COUNT_CONTROL_RECORDS_IN_SEQUENCE: python {events} events {gaps} gaps, open {open} events {open_gaps} gaps");
    }

    fn cache_dir(name: &str) -> std::path::PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("event-vision-sdk-archive-cache-{}-{name}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    type Drained = Result<(Vec<(u16, u16, i16, i64)>, String), String>;

    fn drain(p: &str, probed: Option<&Probed>) -> Drained {
        let mut src = source::<AosOut>(p, (320, 320), TimeBase::Absolute, "point_in_time", probed)?;
        let mut out = Vec::new();
        while let Some(c) = src.next()? {
            if let crate::buf::Cols::Aos(b) = &c.cols {
                out.extend(b.as_slice().iter().map(|r| (r.x, r.y, r.p, r.t)));
            }
        }
        Ok((out, src.final_ledger().map(|l| l.to_json()).unwrap_or_default()))
    }

    fn swap_recovery(kept: &Option<Probed>, other: Recovery) {
        if let Some(slot) = kept {
            let mut slot = slot.lock().unwrap();
            if let Some((bytes, _)) = slot.take() {
                *slot = Some((bytes, other));
            }
        }
    }

    fn probed(p: &str, cache: u64) -> (Info, Option<Probed>) {
        let mut info = Info { kind: crate::reader::Kind::Mcap, format: String::new(), geometry: None, header: Vec::new(), file_size: 0, streams: Vec::new(), stream: None, aedat: None, archive: None };
        probe_info(p, &mut info, "point_in_time", cache).unwrap();
        let kept = info.archive.take();
        (info, kept)
    }

    #[test]
    fn today_an_archive_over_the_cache_budget_keeps_nothing_and_reads_exactly() {
        let dir = cache_dir("over");
        let path = dir.join("over.mcap");
        archive_with_a_counted_heartbeat(&path);
        let p = path.to_str().unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        let (_, kept) = probed(p, size);
        let fresh = drain(p, None);
        let got = drain(p, kept.as_ref());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(kept.is_none(), "ARCHIVE_CACHE_MUST_NOT_EXCEED_ITS_BUDGET");
        assert!(got == fresh && fresh.as_ref().is_ok_and(|f| f.0.len() == 3), "ARCHIVE_OVER_BUDGET_MUST_READ_EXACTLY: {got:?} {fresh:?}");
    }

    #[test]
    fn today_an_archive_within_the_cache_budget_is_reused_exactly() {
        let dir = cache_dir("under");
        let path = dir.join("under.mcap");
        archive_with_a_counted_heartbeat(&path);
        let p = path.to_str().unwrap();
        let fresh = drain(p, None);
        let (_, kept) = probed(p, CACHE_BYTES);
        let was_kept = kept.is_some();
        let got = drain(p, kept.as_ref());
        let (_, swapped) = probed(p, CACHE_BYTES);
        swap_recovery(&swapped, other_recovery(&dir));
        let reused = drain(p, swapped.as_ref());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(was_kept, "ARCHIVE_WITHIN_BUDGET_MUST_BE_KEPT");
        assert!(reused != fresh, "ARCHIVE_WITHIN_BUDGET_MUST_REUSE_THE_KEPT_RECOVERY");
        assert!(got == fresh && fresh.as_ref().is_ok_and(|f| f.0.len() == 3), "ARCHIVE_REUSE_MUST_READ_EXACTLY: {got:?} {fresh:?}");
    }

    fn other_recovery(dir: &std::path::Path) -> Recovery {
        let other = dir.join("other.mcap");
        let d = contract("GenX320", "EVT21", 1 << 16);
        let settings = Settings { level: Level::Close, storage: StorageDecl { probe_bytes: 64 << 10, ..StorageDecl::default() }, ..Settings::default() };
        let mut rec = Recorder::open(Vec::new(), settings, &mut NullProbe, [7; 16], 0, 1).unwrap();
        rec.source(&d, 1).unwrap();
        let only = words(&[0x8000_0001_0000_0000, 0x0000_0005_0000_0003]);
        rec.packet(&wire(&d, 1, Record::RawPacket(&only), &[]).unwrap(), 2000).unwrap();
        rec.packet(&wire(&d, 2, Record::End { last_committed_seq: 1, tail: Tail::Complete }, &[]).unwrap(), 3000).unwrap();
        let (bytes, _) = rec.close(CloseReason::SourceEnd, 10_000).unwrap();
        std::fs::write(&other, &bytes).unwrap();
        recover(&bytes, Mode::PointInTime, &[], &[]).unwrap()
    }

    #[test]
    fn today_a_reread_that_differs_in_one_byte_is_recovered_again() {
        let dir = cache_dir("flip");
        let path = dir.join("flip.mcap");
        archive_with_a_counted_heartbeat(&path);
        let p = path.to_str().unwrap();
        let (_, kept) = probed(p, CACHE_BYTES);
        swap_recovery(&kept, other_recovery(&dir));
        let mut changed = std::fs::read(&path).unwrap();
        let last = changed.len() - 1;
        changed[last] ^= 0x5a;
        std::fs::write(&path, &changed).unwrap();
        let got = drain(p, kept.as_ref());
        let fresh = drain(p, None);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(kept.is_some() && got == fresh, "ARCHIVE_REREAD_MUST_COMPARE_EVERY_BYTE: {got:?} {fresh:?}");
    }
}
