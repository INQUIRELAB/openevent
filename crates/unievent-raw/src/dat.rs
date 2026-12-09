//! Prophesee legacy `.dat` files (decoded events, not an EVT stream): a text header of `% key value` lines,
//! two bytes (event type, event size = 8), then 64-bit little-endian records.
//!
//! Layout (docs.prophesee.ai/stable/data/file_formats/dat.html; OpenEB `event2d.h`, `event_ext_trigger.h`,
//! `dat_event_file_reader.cpp`, commit 9003b54, read for behaviour only):
//!   type 0x00 (Event2d) and 0x0C (CD): ts = bits 31..0, x = 45..32, y = 59..46, p = 63..60
//!   type 0x0E (external trigger):      ts = bits 31..0, p = 35..32, id = 63..58
//!
//! Semantics kept from OpenEB: timestamps are the stored 32-bit microsecond counter, not shifted and not
//! unwrapped (a recording longer than 71 min 35 s shows a backward step), every record is delivered in file
//! order, nothing is dropped for being outside the header's `Width` x `Height`, and a trailing partial record
//! is ignored. Differences: those facts are counted (`time_regressions`, `polarity_not_binary`,
//! `out_of_geometry`, truncated bytes) instead of passing silently, and `Version` other than 2 or a record
//! size other than 8 is refused (OpenEB logs an error and decodes it as version 2 anyway).
//!
//! Clock: one epoch (microsecond ticks, `Opening::Start`) announced before the first record delivered. A file cut on
//! a record boundary leaves no trace in its bytes, so the end of every file read stands in the ledger as an
//! `Io / Unknown` loss of unknown events, as for RAW files: no file is reported complete.

use crate::{RawError, RawHeader};
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;
use unievent_core::count::{Count, Unit};
use unievent_core::{put_cd, CdSpare, ClockEpoch, ClockEpochId, EventCD, Geometry, Opening, Sink, Timestamp};
use unievent_stream::{EventBatch, EventSlice, SoaSink};
use unievent_evidence::{AcquisitionId, Cause, Declaration, LossLedger, LossRecord, ReservedAcquisition, Spans, Stage};

/// The one clock epoch of a file whose records carry their own microsecond times.
pub(crate) const FILE_EPOCH: ClockEpoch = ClockEpoch { id: ClockEpochId(1), tick_hz: 1_000_000, opening: Opening::Start };

/// The record type byte after the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatKind {
    /// Types 0x00 (Event2d) and 0x0C (CD): both are read with the same layout by OpenEB.
    Cd,
    /// Type 0x0E.
    Trigger,
}

/// Anomalies seen while reading; none of them removes an event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DatCounters {
    pub records: u64,
    /// Polarity field not 0 or 1 (delivered unchanged).
    pub polarity_not_binary: u64,
    /// Pixel outside the header's geometry (delivered).
    pub out_of_geometry: u64,
    /// Timestamp smaller than the previous record's by less than 2^31 (a 32-bit counter wrap is not counted).
    pub time_regressions: u64,
    pub reserved_bits: u64,
    /// Bytes at the end of the file that do not make a whole record.
    pub truncated_bytes: u64,
}

pub struct DatReader<R: Read = File> {
    pub header: RawHeader,
    pub kind: DatKind,
    /// `Width` x `Height` from the header, if both are present.
    pub geometry: Option<Geometry>,
    pub counters: DatCounters,
    reader: BufReader<R>,
    chunk: Vec<u8>,
    chunk_size: usize,
    last_t: Timestamp,
    payload_read: u64,
    done: bool,
    acq: AcquisitionId,
    announced: bool,
    /// The payload's bytes, when the reader knows its file's size: the capacity hint for a whole-file read.
    payload_len: Option<u64>,
    /// A second handle of an opened file, for the positioned reads of a parallel decode.
    #[cfg_attr(not(unix), allow(dead_code))]
    file: Option<File>,
    /// Participants of a parallel decode as set ([`DatReader::with_workers`]; 0: by the machine).
    #[cfg_attr(not(unix), allow(dead_code))]
    workers: usize,
    /// Range size of a parallel decode as set (0: by the rule).
    #[cfg_attr(not(unix), allow(dead_code))]
    range_bytes: usize,
    /// Ranges the last `decode_all` decoded at once.
    parallel: usize,
    #[cfg(unix)]
    located: std::sync::OnceLock<Vec<(&'static str, (u64, u64), (u64, u64))>>,
}

impl DatReader<File> {
    /// Opens a file with a stable source-generation identity ([`AcquisitionId::for_file`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RawError> {
        let path = path.as_ref();
        let f = File::open(path)?;
        let metadata = f.metadata()?;
        let acquisition = AcquisitionId::for_file(path, &metadata);
        let dup = f.try_clone().ok();
        let mut r = Self::new(f)?;
        r.acq = acquisition;
        r.payload_len = Some(metadata.len().saturating_sub(r.header.header_bytes));
        r.file = dup;
        Ok(r)
    }
}

impl<R: Read> DatReader<R> {
    pub fn new(inner: R) -> Result<Self, RawError> {
        let mut reader = BufReader::with_capacity(1 << 16, inner);
        let mut header = RawHeader::read(&mut reader)?;
        if let Some(v) = header.get("Version") {
            if v != "2" {
                return Err(RawError::UnsupportedFormat(format!("dat Version {v}")));
            }
        }
        let mut ts = [0u8; 2];
        reader.read_exact(&mut ts).map_err(|e| match e.kind() {
            io::ErrorKind::UnexpectedEof => RawError::BadHeader(format!("dat type/size bytes: {e}")),
            _ => RawError::Io(e),
        })?;
        header.header_bytes += 2;
        if ts[1] != 8 {
            return Err(RawError::UnsupportedFormat(format!("dat record size {}", ts[1])));
        }
        let kind = match ts[0] {
            0x00 | 0x0C => DatKind::Cd,
            0x0E => DatKind::Trigger,
            t => return Err(RawError::UnsupportedFormat(format!("dat event type 0x{t:02X}"))),
        };
        let dim = |k: &str| header.get(k).and_then(|v| v.parse::<u16>().ok());
        let geometry = dim("Width").zip(dim("Height")).map(|(w, h)| Geometry::new(w, h));
        Ok(Self {
            header,
            kind,
            geometry,
            counters: DatCounters::default(),
            reader,
            chunk: Vec::new(),
            chunk_size: 1 << 18,
            last_t: 0,
            payload_read: 0,
            done: false,
            acq: AcquisitionId::mint(),
            announced: false,
            payload_len: None,
            file: None,
            workers: 0,
            range_bytes: 0,
            parallel: 0,
            #[cfg(unix)]
            located: std::sync::OnceLock::new(),
        })
    }

    /// The recording's durable identity ([`AcquisitionId`] below 2^63), overriding the file fingerprint from
    /// [`Self::open`] or the process-local id from [`Self::new`]. A minted id is refused
    /// ([`ReservedAcquisition`] names the range).
    pub fn with_acquisition(mut self, acq: AcquisitionId) -> Result<Self, ReservedAcquisition> {
        self.acq = acq.checked_durable()?;
        Ok(self)
    }

    pub fn with_chunk_size(mut self, bytes: usize) -> Self {
        self.chunk_size = (bytes.max(8)) & !7;
        self.chunk.clear();
        self
    }

    /// Participants of a whole-file decode of an opened CD file ([`DatReader::decode_all`] into a sink that lends rows
    /// and coalesces flushes): with 0, the default, the CPUs this process may run on (at most 16), and a payload under
    /// 8 MiB stays on the calling thread; 1 keeps every payload there; n > 1 takes n threads, the calling one among
    /// them, at any size. The events, counters and ledger are the same for every count.
    pub fn with_workers(mut self, n: usize) -> Self {
        self.workers = n;
        self
    }

    /// The size of the ranges a parallel decode cuts (0, the default: by its rule), for tests that put a seam on
    /// every record.
    #[doc(hidden)]
    pub fn with_range_bytes(mut self, bytes: usize) -> Self {
        self.range_bytes = bytes;
        self
    }

    /// Ranges the last [`DatReader::decode_all`] decoded on several threads at once (0: it decoded serially).
    pub fn parallel_ranges(&self) -> usize {
        self.parallel
    }

    /// The header geometry, or the full 14-bit address space when the header has none.
    pub fn geometry(&self) -> Geometry {
        self.geometry.unwrap_or(Geometry::new(1 << 14, 1 << 14))
    }

    pub fn payload_bytes_read(&self) -> u64 {
        self.payload_read
    }

    /// Reads up to one chunk (a whole number of records unless the file ends) and pushes it into `sink`.
    /// Returns false at end of file (after the trailing partial record, if any, has been counted).
    pub fn next_chunk<S: Sink>(&mut self, sink: &mut S) -> Result<bool, RawError> {
        if self.done {
            return Ok(false);
        }
        if self.chunk.len() != self.chunk_size { self.chunk.resize(self.chunk_size, 0); }
        let mut n = 0;
        while n < self.chunk.len() {
            match self.reader.read(&mut self.chunk[n..]) {
                Ok(0) => {
                    self.done = true;
                    break;
                }
                Ok(k) => n += k,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(self.push_chunk(n, sink))
    }

    fn push_chunk<S: Sink>(&mut self, n: usize, sink: &mut S) -> bool {
        self.payload_read += n as u64;
        let whole = n & !7;
        if self.done {
            self.counters.truncated_bytes += (n - whole) as u64;
        }
        let (w, h) = self.geometry.map_or((u32::MAX, u32::MAX), |g| (g.width as u32, g.height as u32));
        if whole > 0 && !self.announced {
            self.announced = true;
            sink.clock_epoch(FILE_EPOCH, (u64::from_le_bytes(self.chunk[..8].try_into().unwrap()) & 0xFFFF_FFFF) as Timestamp);
        }
        let c = &mut self.counters;
        let mut last_t = self.last_t;
        let (mut polarity, mut geometry, mut regressions) = (0, 0, 0);
        match self.kind {
            DatKind::Cd => {
                // Records go straight into the sink's columns while it lends rows (one capacity check per loan, no
                // call per record; a loan may hold fewer rows than asked, and an empty one ends the loans), then into
                // its record slots a buffer at a time, then one `cd` each; the counts are summed in locals.
                let recs = &self.chunk[..whole];
                let (n, mut done) = (whole / 8, 0);
                while done < n {
                    let Some(mut sp) = sink.cd_spare(n - done) else { break };
                    let k = sp.room().min(n - done);
                    if k == 0 {
                        break;
                    }
                    let c = cd_records_fill(&recs[8 * done..8 * (done + k)], (w, h), &mut last_t, &mut sp);
                    (polarity, geometry, regressions) = (polarity + c.0, geometry + c.1, regressions + c.2);
                    done += k;
                }
                while done < n {
                    let Some(slots) = sink.cd_slots(n - done) else { break };
                    let k = slots.len();
                    if k == 0 {
                        break;
                    }
                    let c = cd_records_into(&recs[8 * done..8 * (done + k)], (w, h), &mut last_t, slots);
                    (polarity, geometry, regressions) = (polarity + c.0, geometry + c.1, regressions + c.2);
                    unsafe { sink.cd_commit_written(k, c.2 == 0) };
                    done += k;
                }
                let c = cd_records(&recs[8 * done..], (w, h), &mut last_t, |x, y, p, t| sink.cd(x, y, p, t));
                (polarity, geometry, regressions) = (polarity + c.0, geometry + c.1, regressions + c.2);
            }
            DatKind::Trigger => {
                for r in self.chunk[..whole].chunks_exact(8) {
                    let v = u64::from_le_bytes(r.try_into().unwrap());
                    let t = (v & 0xFFFF_FFFF) as Timestamp;
                    let (back, reserved) = trigger_flags(v, &mut last_t);
                    regressions += back;
                    c.reserved_bits += reserved;
                    sink.trigger(t, ((v >> 58) & 0x3F) as u8, (v >> 32) & 0xF != 0);
                }
            }
        }
        c.polarity_not_binary += polarity;
        c.out_of_geometry += geometry;
        c.time_regressions += regressions;
        c.records += (whole / 8) as u64;
        self.last_t = last_t;
        sink.flush();
        !self.done || whole > 0
    }

    /// Decodes the rest of the file into `sink`; an opened CD file read from its start gives the sink one capacity hint
    /// first, and into a sink that lends rows and coalesces flushes decodes on several threads
    /// ([`DatReader::with_workers`]), with the same output.
    pub fn decode_all<S: Sink>(&mut self, sink: &mut S) -> Result<(), RawError> {
        if let (Some(n), DatKind::Cd, 0) = (self.payload_len, self.kind, self.payload_read) {
            sink.reserve_events(usize::try_from(n / 8).unwrap_or(usize::MAX));
        }
        #[cfg(unix)]
        {
            self.decode_parallel(sink)?;
            self.decode_records_parallel(sink)?;
        }
        while self.next_chunk(sink)? {}
        Ok(())
    }

    /// Everything into an [`EventBatch`] (CD files only; trigger files give an empty batch), with the ledger.
    pub fn read_all(&mut self) -> Result<(EventBatch, LossLedger), RawError> {
        let mut batch = EventBatch::new(self.geometry());
        self.decode_all(&mut SoaSink::new(&mut batch))?;
        Ok((batch, self.ledger()))
    }

    /// What the file tells of its losses so far, in this reader's acquisition: a partial last record
    /// (`Io / TruncatedStream`), the anomalies, and once the whole file is read its end as `Io / Unknown`, events
    /// unknown (a cut on a record boundary is not detectable from the bytes).
    pub fn ledger(&self) -> LossLedger {
        let mut l = LossLedger::for_acquisition(self.acq);
        let c = &self.counters;
        if c.truncated_bytes > 0 {
            l.record(Stage::Io, Cause::TruncatedStream, 0, c.truncated_bytes, Count::exact(Unit::Events, c.truncated_bytes.div_ceil(8)), Some(self.payload_read - c.truncated_bytes));
        }
        if c.reserved_bits > 0 {
            l.record(Stage::Decode, Cause::ReservedWord, c.reserved_bits, 0, Count::at_least(Unit::Events, 0), None);
        }
        if c.time_regressions > 0 {
            l.record(Stage::Decode, Cause::TimestampRegression, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        if self.done {
            let end = LossRecord { stage: Stage::Io, cause: Cause::Unknown, frames: 0, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: Some(self.payload_read) };
            let id = l.witness(end, Spans::default());
            l.declare(id, Declaration::RawEof { payload_bytes: self.payload_read });
        }
        l.anomaly(Stage::Decode, "reserved_bits", c.reserved_bits);
        l.anomaly(Stage::Decode, "polarity_not_binary", c.polarity_not_binary);
        l.anomaly(Stage::Decode, "out_of_geometry", c.out_of_geometry);
        l.anomaly(Stage::Decode, "time_regressions", c.time_regressions);
        #[cfg(unix)]
        if self.done {
            for &(name, bytes, events) in self.located.get_or_init(|| self.locate()) {
                l.site(Stage::Decode, name, bytes, Some(events));
                match name {
                    "reserved_bits" => l.place(Stage::Decode, Cause::ReservedWord, bytes.0),
                    "time_regressions" => l.place(Stage::Decode, Cause::TimestampRegression, bytes.0),
                    _ => {}
                }
            }
        }
        l
    }

    #[cfg(unix)]
    #[cold]
    fn locate(&self) -> Vec<(&'static str, (u64, u64), (u64, u64))> {
        const NAMES: [&str; 4] = ["polarity_not_binary", "out_of_geometry", "time_regressions", "reserved_bits"];
        let c = &self.counters;
        let total = [c.polarity_not_binary, c.out_of_geometry, c.time_regressions, c.reserved_bits];
        let mut found: [Option<(&'static str, (u64, u64), (u64, u64))>; 4] = [None; 4];
        let Some(f) = self.file.as_ref() else { return Vec::new() };
        if total.iter().all(|&n| n == 0) {
            return Vec::new();
        }
        let (w, h) = self.geometry.map_or((u32::MAX, u32::MAX), |g| (g.width as u32, g.height as u32));
        let mut last: Timestamp = 0;
        let mut buf = vec![0u8; 1 << 20];
        let (mut pos, len) = (0u64, self.payload_read & !7);
        while pos < len && (0..4).any(|j| total[j] > 0 && found[j].is_none()) {
            let cap = (len - pos).min(buf.len() as u64) as usize;
            let n = crate::locate::read_at(f, &mut buf[..cap], self.header.header_bytes + pos) & !7;
            if n == 0 {
                break;
            }
            for (i, r) in buf[..n].chunks_exact(8).enumerate() {
                let at = pos + 8 * i as u64;
                let hits = match self.kind {
                    DatKind::Cd => {
                        let (a, b, t) = cd_records(r, (w, h), &mut last, |_, _, _, _| {});
                        [a, b, t, 0]
                    }
                    DatKind::Trigger => {
                        let (t, reserved) = trigger_flags(u64::from_le_bytes(r.try_into().unwrap()), &mut last);
                        [0, 0, t, reserved]
                    }
                };
                for j in 0..4 {
                    if hits[j] > 0 && found[j].is_none() {
                        let lo = if j == 2 { at.saturating_sub(8) } else { at };
                        found[j] = Some((NAMES[j], (lo, at + 8), (lo / 8, at / 8 + 1)));
                    }
                }
            }
            pos += n as u64;
        }
        found.into_iter().flatten().collect()
    }
}

#[inline(always)]
fn trigger_flags(v: u64, last: &mut Timestamp) -> (u64, u64) {
    let t = (v & 0xFFFF_FFFF) as Timestamp;
    let back = (t < *last && *last - t < 1 << 31) as u64;
    *last = t;
    (back, ((v >> 36) & 0x3F_FFFF != 0) as u64)
}

/// Whole-file CD decode on several threads (`DatReader::decode_all` on an opened file): after a serial head of one
/// chunk (it announces the clock epoch), the rest is cut into ranges of whole records, each written at once into its
/// rows of one loan, seeded with the time of the record before it, so each time regression is counted once. The rows
/// count, and the counters merge, only when every range wrote its rows; otherwise nothing counts and the rest is
/// decoded serially from the head's end.
#[cfg(unix)]
mod parallel {
    use super::{cd_records, DatKind, DatReader};
    use crate::par::{cut, in_order, lends_slots, on_blocks, participants, read_range, Spare, SERIAL_BELOW, SERIAL_CHUNK};
    use crate::RawError;
    use std::io::Read;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::Mutex;
    use unievent_core::{EventCD, Filled, RowRange, Sink, Timestamp};

    /// One range's proof, its polarity, geometry and regression counts, and its last record's time.
    type Done = (Filled, (u64, u64, u64), Timestamp);

    /// The records of `recs` written into `rows` (as many), and their counts from `last_t`, the time before them.
    fn fill(recs: &[u8], wh: (u32, u32), last_t: Timestamp, rows: RowRange<'_>) -> Done {
        let (mut last, mut flags, mut back) = (last_t, 0u64, false);
        let bias = super::flag_bias(wh);
        let filled = rows.fill(|i| {
            let (x, y, p, t) = super::record(&recs[8 * i..8 * i + 8]);
            flags |= super::anomaly_bits(x, y, p, bias);
            back |= t < last && last - t < 1 << 31;
            last = t;
            (x, y, p, t)
        });
        let counts = if flags & super::ANOMALY == 0 && !back { (0, 0, 0) } else { cd_records(recs, wh, &mut { last_t }, |_, _, _, _| {}) };
        (filled, counts, last)
    }

    impl<R: Read> DatReader<R> {
        /// The rest of an opened CD file on several threads into `sink`, which then holds every record and this reader
        /// is done; when the conditions do not hold or a range fails, at most the serial head is decoded, and the
        /// caller decodes the rest serially.
        pub(crate) fn decode_parallel<S: Sink>(&mut self, sink: &mut S) -> Result<(), RawError> {
            self.parallel = 0;
            let p = participants(self.workers);
            let Some(payload) = self.payload_len else { return Ok(()) };
            if self.file.is_none() || p < 2 || self.payload_read != 0 || self.kind != DatKind::Cd || !sink.coalesces_flushes() || (self.workers == 0 && payload < SERIAL_BELOW) {
                return Ok(());
            }
            if !self.next_chunk(sink)? || self.done {
                return Ok(());
            }
            let (start, end) = (self.header.header_bytes + self.payload_read, self.header.header_bytes + payload);
            let Some(file) = &self.file else { return Ok(()) };
            if start >= end || file.metadata()?.len() != end {
                return Ok(());
            }
            let whole_end = start + ((end - start) & !7);
            if whole_end == start {
                return Ok(());
            }
            let ranges = cut(start, whole_end, p, self.range_bytes as u64, 8);
            let Ok(total) = usize::try_from((whole_end - start) / 8) else { return Ok(()) };
            let Some(mut sp) = sink.cd_spare(total) else { return Ok(()) };
            if sp.room() < total {
                return Ok(());
            }
            let mut lent = sp.ranges();
            let rows: Vec<Mutex<Option<RowRange<'_>>>> = ranges.iter().map(|&(a, b)| Mutex::new(lent.take(((b - a) / 8) as usize))).collect();
            let stop = AtomicBool::new(false);
            let out: Vec<Mutex<Option<Done>>> = ranges.iter().map(|_| Mutex::new(None)).collect();
            let (wh, head_t) = (self.geometry.map_or((u32::MAX, u32::MAX), |g| (g.width as u32, g.height as u32)), self.last_t);
            #[cfg(test)]
            let _phase = crate::worker_identity_tests::phase(crate::worker_identity_tests::Phase::DatRowfill);
            on_blocks(p, ranges.len(), |block| {
                let mut buf = Vec::new();
                for (i, &(a, b)) in block.clone().zip(&ranges[block]) {
                    if stop.load(Relaxed) {
                        break;
                    }
                    let row = rows[i].lock().unwrap_or_else(|e| e.into_inner()).take();
                    // a later range reads the record before it too, for its first regression test
                    let from = if i == 0 { a } else { a - 8 };
                    let (Some(row), true) = (row, read_range(file, (from, b), &mut buf)) else {
                        stop.store(true, Relaxed);
                        break;
                    };
                    let (seed, recs) = if i == 0 { (head_t, &buf[..]) } else { (super::record(&buf[..8]).3, &buf[8..]) };
                    *out[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(fill(recs, wh, seed, row));
                }
            });
            drop(rows);
            let Some(done) = out.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect::<Option<Vec<Done>>>() else { return Ok(()) };
            let mut tail = [0u8; 7];
            let t = (end - whole_end) as usize;
            if file.read_exact_at(&mut tail[..t], whole_end).is_err() {
                return Ok(());
            }
            let (proofs, rest): (Vec<Filled>, Vec<((u64, u64, u64), Timestamp)>) = done.into_iter().map(|(f, c, l)| (f, (c, l))).unzip();
            let counted = sp.commit(proofs);
            drop(sp);
            assert_eq!(counted, total, "parallel DAT: proofs of consecutive ranges counted short");
            let c = &mut self.counters;
            for &((polarity, geometry, back), last) in &rest {
                c.polarity_not_binary += polarity;
                c.out_of_geometry += geometry;
                c.time_regressions += back;
                self.last_t = last;
            }
            c.records += total as u64;
            c.truncated_bytes += t as u64;
            self.payload_read = payload;
            self.parallel = ranges.len();
            self.done = true;
            sink.flush();
            Ok(())
        }

        pub(crate) fn decode_records_parallel<S: Sink>(&mut self, sink: &mut S) -> Result<(), RawError> {
            let p = participants(self.workers);
            let Some(payload) = self.payload_len else { return Ok(()) };
            if self.done || self.file.is_none() || p < 2 || self.payload_read != 0 || self.kind != DatKind::Cd || (self.workers == 0 && payload < SERIAL_BELOW) || !lends_slots(sink) {
                return Ok(());
            }
            if !self.next_chunk(sink)? || self.done {
                return Ok(());
            }
            let (start, end) = (self.header.header_bytes + self.payload_read, self.header.header_bytes + payload);
            let file = match &self.file {
                Some(f) => f.try_clone()?,
                None => return Ok(()),
            };
            if start >= end || file.metadata()?.len() != end {
                return Ok(());
            }
            let whole_end = start + ((end - start) & !7);
            let ranges = if whole_end > start { cut(start, whole_end, p, self.range_bytes as u64, 8) } else { Vec::new() };
            let (wh, head_t) = (self.geometry.map_or((u32::MAX, u32::MAX), |g| (g.width as u32, g.height as u32)), self.last_t);
            let (bufs, outs) = (Spare::<u8>::new(), Spare::<EventCD>::new());
            let make = |i: usize| {
                let (a, b) = ranges[i];
                let mut buf = bufs.take();
                if !read_range(&file, (if i == 0 { a } else { a - 8 }, b), &mut buf) {
                    bufs.give(buf);
                    return None;
                }
                let (mut last, recs) = if i == 0 { (head_t, &buf[..]) } else { (super::record(&buf[0..8]).3, &buf[8..]) };
                let mut out = outs.take();
                out.resize(recs.len() / 8, EventCD::default());
                let counts = super::cd_records_into(recs, wh, &mut last, &mut out);
                bufs.give(buf);
                Some((out, counts, last))
            };
            let (counters, last_t) = (&mut self.counters, &mut self.last_t);
            let taken = in_order(p, ranges.len(), make, |(out, (polarity, geometry, back), last): (Vec<EventCD>, (u64, u64, u64), Timestamp)| {
                sink.cd_records(&out);
                sink.flush();
                counters.polarity_not_binary += polarity;
                counters.out_of_geometry += geometry;
                counters.time_regressions += back;
                counters.records += out.len() as u64;
                *last_t = last;
                outs.give(out);
                true
            })
            .unwrap_or(0);
            let mut at = if taken == ranges.len() { whole_end } else { ranges[taken].0 };
            self.payload_read = at - self.header.header_bytes;
            self.parallel = taken;
            while !self.done {
                if self.chunk.len() != SERIAL_CHUNK {
                    self.chunk.resize(SERIAL_CHUNK, 0);
                }
                let mut n = 0;
                while n < self.chunk.len() {
                    match file.read_at(&mut self.chunk[n..], at + n as u64) {
                        Ok(0) => {
                            self.done = true;
                            break;
                        }
                        Ok(k) => n += k,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(e) => return Err(e.into()),
                    }
                }
                at += n as u64;
                self.push_chunk(n, sink);
            }
            Ok(())
        }
    }
}

/// Decodes whole CD records into `put`, in order; returns the records whose polarity is not 0 or 1, those outside
/// `w` x `h`, and the time regressions (from `last_t`, which it advances).
#[inline(always)]
fn cd_records(recs: &[u8], (w, h): (u32, u32), last_t: &mut Timestamp, mut put: impl FnMut(u16, u16, u8, Timestamp)) -> (u64, u64, u64) {
    let (mut polarity, mut geometry, mut regressions, mut last) = (0, 0, 0, *last_t);
    for r in recs.chunks_exact(8) {
        let (x, y, p, t) = record(r);
        polarity += (p > 1) as u64;
        geometry += (x as u32 >= w || y as u32 >= h) as u64;
        regressions += (t < last && last - t < 1 << 31) as u64;
        last = t;
        put(x, y, p, t);
    }
    *last_t = last;
    (polarity, geometry, regressions)
}

/// [`cd_records`] into record slots, one record per slot. The pass that writes the slots only gathers flags (the
/// common block has no anomaly); a flagged block is counted again record by record.
#[inline(always)]
fn cd_records_into(recs: &[u8], (w, h): (u32, u32), last_t: &mut Timestamp, slots: &mut [EventCD]) -> (u64, u64, u64) {
    let bias = flag_bias((w, h));
    let (first, mut last, mut flags, mut back) = (*last_t, *last_t, 0u64, false);
    for (s, r) in slots.iter_mut().zip(recs.chunks_exact(8)) {
        let (x, y, p, t) = record(r);
        flags |= anomaly_bits(x, y, p, bias);
        back |= t < last && last - t < 1 << 31;
        last = t;
        put_cd(s, x, y, p, t);
    }
    *last_t = last;
    if flags & ANOMALY == 0 && !back {
        return (0, 0, 0);
    }
    let n = slots.len().min(recs.len() / 8);
    cd_records(&recs[..8 * n], (w, h), &mut { first }, |_, _, _, _| {})
}

/// [`cd_records`] into a spare's rows in one fill, flags gathered as in [`cd_records_into`].
#[inline(always)]
fn cd_records_fill(recs: &[u8], (w, h): (u32, u32), last_t: &mut Timestamp, sp: &mut CdSpare<'_>) -> (u64, u64, u64) {
    let bias = flag_bias((w, h));
    let (first, mut last, mut flags, mut back) = (*last_t, *last_t, 0u64, false);
    sp.fill(recs.len() / 8, |i| {
        let (x, y, p, t) = record(&recs[8 * i..8 * i + 8]);
        flags |= anomaly_bits(x, y, p, bias);
        back |= t < last && last - t < 1 << 31;
        last = t;
        (x, y, p, t)
    });
    *last_t = last;
    if flags & ANOMALY == 0 && !back {
        return (0, 0, 0);
    }
    cd_records(recs, (w, h), &mut { first }, |_, _, _, _| {})
}

/// The bits [`anomaly_bits`] sets for an anomaly.
const ANOMALY: u64 = 0x4000 | 0x4000 << 16 | 0x7 << 32;

/// x + 0x4000 - w reaches bit 14 exactly when x >= w (x and y have 14 bits), y likewise bit 30, and p > 1 sets a bit
/// from 32 on: a record is an anomaly exactly when one of [`ANOMALY`]'s bits is set.
#[inline(always)]
fn anomaly_bits(x: u16, y: u16, p: u8, (bx, by): (u64, u64)) -> u64 {
    (x as u64 + bx) | (y as u64 + by) << 16 | ((p >> 1) as u64) << 32
}

/// The biases of [`anomaly_bits`]: 0x4000 less the width and the height (none for a geometry wider than 14 bits).
#[inline(always)]
fn flag_bias((w, h): (u32, u32)) -> (u64, u64) {
    let bias = |n: u32| if n <= 0x4000 { (0x4000 - n) as u64 } else { 0 };
    (bias(w), bias(h))
}

/// One 8-byte CD record: 32-bit time, then x and y (14 bits each) and polarity (4 bits).
#[inline(always)]
fn record(r: &[u8]) -> (u16, u16, u8, Timestamp) {
    let v = u64::from_le_bytes(r.try_into().unwrap());
    (((v >> 32) & 0x3FFF) as u16, ((v >> 46) & 0x3FFF) as u16, ((v >> 60) & 0xF) as u8, (v & 0xFFFF_FFFF) as Timestamp)
}

/// Writes a CD `.dat` file (Version 2): times outside 0..2^32 us are refused, never wrapped.
pub fn write_dat(path: impl AsRef<Path>, events: &EventSlice, date: &str) -> Result<u64, RawError> {
    // x and y are 14-bit fields: refuse what they cannot hold (and polarity other than 0/1) before creating the file.
    for i in 0..events.len() {
        if events.x[i] > 0x3FFF || events.y[i] > 0x3FFF || events.p[i] > 1 || !(0..1i64 << 32).contains(&events.t[i]) {
            return Err(RawError::Encode(unievent_evt::encode::EncodeError::Unrepresentable { index: i }));
        }
    }
    let mut f = io::BufWriter::new(File::create(path)?);
    write!(
        f,
        "% Data file containing CD events.\n% Version 2\n% Date {date}\n% Height {}\n% Width {}\n",
        events.geometry.height, events.geometry.width
    )?;
    f.write_all(&[0x0C, 8])?;
    for i in 0..events.len() {
        let w = (events.t[i] as u64 & 0xFFFF_FFFF)
            | (events.x[i] as u64 & 0x3FFF) << 32
            | (events.y[i] as u64 & 0x3FFF) << 46
            | (events.p[i] as u64 & 0xF) << 60;
        f.write_all(&w.to_le_bytes())?;
    }
    f.flush()?;
    Ok(events.len() as u64 * 8)
}
