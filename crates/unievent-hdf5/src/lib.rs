//! Prophesee HDF5 event files (`/CD/events`, ECF-compressed), read without libhdf5 or the ECF plugin.
//!
//! A Prophesee file holds `/CD/events` (compound `{x: u16, y: u16, p: i16, t: i64}`, chunked, filter 0x8ECF) and
//! `/EXT_TRIGGER/events`, plus root attributes (`geometry` "WxH", `generation`, `system_ID`, ...). This crate
//! reads the CD events: the container is parsed by [`h5`] (classic layout only; others are refused) and each chunk
//! is decoded by [`ecf`] (a port of Prophesee's hdf5_ecf decoder). Timestamps are the stored microseconds.
//! Differences from libhdf5 + plugin: a chunk that fails to decode or holds more events than the dataset length
//! implies is skipped and recorded in the loss ledger (libhdf5 returns an error for the whole read); the last ECF
//! chunk below the extent that holds fewer is delivered whole and the shortfall recorded as a possible loss, and a
//! short chunk anywhere else is skipped as an exact loss;
//! an edge chunk padded to the full chunk size (as libhdf5 writes it) is read up to the dataset length;
//! trigger events are not decoded but counted: `/EXT_TRIGGER/events` is recorded as `Decode / UnsupportedEventClass`,
//! its extent exact or, when the dataset cannot be read, at least 0; polarity values other than 0/1 are delivered and counted; chunks indexed past the
//! dataset's extent are skipped as libhdf5 does and counted, their stored events a possible loss (`Io / Unknown`, 0 up
//! to the events they hold: a writer that stopped before it grew the extent leaves real events there). Clock: one
//! epoch (microsecond ticks, `Opening::Start`) announced before the first event delivered.
#![forbid(unsafe_code)]

pub mod ecf;
pub mod h5;
pub mod plain;
mod parallel;
mod whole;

use h5::{ChunkRef, ChunkedDataset, File, H5Error};
use std::fs::File as FsFile;
use std::io::{BufReader, Read, Seek};
use std::path::Path;
use unievent_core::count::{Count, Unit};
use unievent_core::{ClockEpoch, ClockEpochId, Geometry, Opening, Sink};
use unievent_stream::{EventBatch, SoaSink};
use unievent_evidence::{AcquisitionId, Cause, LossLedger, ReservedAcquisition, Stage};

/// The one clock epoch of a file whose events carry their own microsecond times.
const FILE_EPOCH: ClockEpoch = ClockEpoch { id: ClockEpochId(1), tick_hz: 1_000_000, opening: Opening::Start };

/// The HDF5 filter id of the ECF codec.
pub const ECF_FILTER_ID: u16 = 0x8ECF;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hdf5Counters {
    pub chunks: u64,
    pub events: u64,
    /// Chunks that failed to read or decode, and the events the dataset length says they held.
    pub bad_chunks: u64,
    pub lost_events: u64,
    /// Events beyond the geometry, delivered.
    pub out_of_geometry: u64,
    pub polarity_not_binary: u64,
    /// Emitted CD timestamps strictly decreased relative to the preceding emitted event.
    pub cd_time_regressions: u64,
    /// Events dropped because x or y are outside u16 sink range (never happens with u16 sources; kept for symmetry).
    pub events_beyond_dataset_len: u64,
    /// Chunk references off a chunk boundary, duplicated, or overlapping one already delivered: skipped.
    pub bad_chunk_refs: u64,
    /// Chunks indexed at or past the dataset's extent (skipped), their stored bytes and events, and how many of them
    /// could not be read for a count.
    pub chunks_past_extent: u64,
    pub bytes_past_extent: u64,
    pub events_past_extent: u64,
    pub past_extent_unknown_count: u64,
    pub short_chunks: u64,
    pub short_events: u64,
}

/// Where a chunk-at-a-time traversal stands: the next index entry, the end of what was delivered, the last timestamp
/// emitted, and the last chunk the dataset extent reaches.
#[derive(Clone, Copy, Debug)]
pub struct Traversal {
    next: usize,
    next_start: u64,
    previous: i64,
    last: Option<u64>,
    done: bool,
}

#[inline(never)]
fn deliver<S: Sink>(sink: &mut S, x: &[u16], y: &[u16], p: &[u8], t: &[i64]) {
    sink.cd_columns(x, y, p, t);
    sink.flush();
}

pub struct Hdf5Reader<R: Read + Seek = BufReader<FsFile>> {
    file: File<R>,
    pub attrs: Vec<(String, String)>,
    /// From the root `geometry` attribute, when present.
    pub geometry: Option<Geometry>,
    pub dataset: ChunkedDataset,
    pub counters: Hdf5Counters,
    scratch: ecf::Scratch,
    raw: Vec<u8>,
    acq: AcquisitionId,
    announced: bool,
    triggers: Option<Option<u64>>,
}

fn truncated(path: &Path, len: u64, e: H5Error) -> H5Error {
    let mut head = [0u8; 64];
    let n = FsFile::open(path).and_then(|mut f| f.read(&mut head)).unwrap_or(0);
    match h5::declared_eof(&head[..n]) {
        Some(eof) if eof > len => H5Error::Corrupt(format!("truncated: the file holds {len} of the {eof} bytes its superblock declares ({e})")),
        _ => e,
    }
}

/// Announces the file's clock epoch once per traversal, before the first event delivered (`first`: its time); both
/// decode paths call it.
fn announce<S: Sink>(announced: &mut bool, first: Option<i64>, sink: &mut S) {
    if let (Some(t), false) = (first, *announced) {
        *announced = true;
        sink.clock_epoch(FILE_EPOCH, t);
    }
}

impl Hdf5Reader<BufReader<FsFile>> {
    /// Opens a file with a stable source-generation identity ([`AcquisitionId::for_file`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, H5Error> {
        let path = path.as_ref();
        let file = FsFile::open(path)?;
        let meta = file.metadata()?;
        let acquisition = AcquisitionId::for_file(path, &meta);
        let mut reader = Self::new(BufReader::with_capacity(1 << 16, file)).map_err(|e| truncated(path, meta.len(), e))?;
        reader.acq = acquisition;
        Ok(reader)
    }
}

impl<R: Read + Seek> Hdf5Reader<R> {
    pub fn new(r: R) -> Result<Self, H5Error> {
        let mut file = File::open(r)?;
        let root_addr = file.root;
        let root = file.header(root_addr)?;
        let attrs = file.string_attrs(&root)?;
        let geometry = attrs.iter().find(|(k, _)| k == "geometry").and_then(|(_, v)| {
            let (w, h) = v.split_once('x')?;
            Some(Geometry::new(w.trim().parse().ok()?, h.trim().parse().ok()?))
        });
        let ev = file.resolve("CD/events")?;
        let msgs = file.header(ev)?;
        let mut dataset = file.chunked_dataset(&msgs)?;
        if !dataset.compound || dataset.elem_size != 16 {
            return Err(H5Error::Unsupported(format!("CD/events element is not the 16-byte compound (size {})", dataset.elem_size)));
        }
        // Chunks the filter skipped are read at fixed offsets: accept exactly Prophesee's schema.
        let want = [("x", 0u64, 2u64, false), ("y", 2, 2, false), ("p", 4, 2, true), ("t", 8, 8, true)];
        let ok = dataset.members.len() == want.len()
            && dataset.members.iter().zip(want).all(|(m, (n, o, sz, signed))| m.name == n && m.offset == o && m.size == sz && m.signed == signed && !m.big_endian);
        if !ok {
            return Err(H5Error::Unsupported(format!("CD/events compound members {:?} (only x:u16@0, y:u16@2, p:i16@4, t:i64@8, little-endian)", dataset.members)));
        }
        if dataset.filters.is_empty() {
            dataset.chunks.iter_mut().for_each(|c| c.filter_mask |= 1);
        } else if dataset.filters != [ECF_FILTER_ID] {
            return Err(H5Error::Unsupported(format!("CD/events filters {:?} (only the ECF filter {ECF_FILTER_ID:#x}, or none)", dataset.filters)));
        }
        let triggers = match file.resolve("EXT_TRIGGER") {
            Err(H5Error::NotFound(_)) => None,
            group => Some(group.and_then(|_| file.resolve("EXT_TRIGGER/events")).and_then(|a| file.header(a)).and_then(|m| h5::extent(&m)).ok()),
        };
        Ok(Self {
            file,
            attrs,
            geometry,
            dataset,
            counters: Hdf5Counters::default(),
            scratch: ecf::Scratch::default(),
            raw: Vec::new(),
            acq: AcquisitionId::mint(),
            announced: false,
            triggers,
        })
    }

    /// The recording's durable identity ([`AcquisitionId`] below 2^63), overriding the file fingerprint from
    /// [`Self::open`] or the process-local id from [`Self::new`]. A minted id is refused
    /// ([`ReservedAcquisition`] names the range).
    pub fn with_acquisition(mut self, acq: AcquisitionId) -> Result<Self, ReservedAcquisition> {
        self.acq = acq.checked_durable()?;
        Ok(self)
    }

    /// The stored (still ECF-encoded) bytes of chunk `i` in file order; for tools and tests.
    pub fn raw_chunk(&mut self, i: usize) -> Result<Vec<u8>, H5Error> {
        let c = *self.dataset.chunks.get(i).ok_or_else(|| H5Error::NotFound(format!("chunk {i}")))?;
        self.file.src.at(c.addr, h5::to_len(c.size as u64)?)
    }

    pub fn geometry(&self) -> Geometry {
        self.geometry.unwrap_or(Geometry::new(1 << 15, 1 << 15))
    }

    /// Number of events the dataset declares.
    pub fn len(&self) -> u64 {
        self.dataset.len
    }
    pub fn is_empty(&self) -> bool {
        self.dataset.len == 0
    }

    pub fn decode_all<S: Sink>(&mut self, sink: &mut S) -> Result<(), H5Error> {
        let mut tr = self.traversal();
        sink.reserve_events(self.event_bound());
        while let Some((x, y, p, t)) = self.next_columns(&mut tr, sink) {
            deliver(sink, x, y, p, t);
        }
        Ok(())
    }

    /// Starts a traversal of the stored chunks in index order for [`Self::next_columns`], with the accounting of
    /// [`Self::decode_all`] (which is such a traversal); the clock epoch is announced again before its first event.
    pub fn traversal(&mut self) -> Traversal {
        self.announced = false;
        Traversal { next: 0, next_start: 0, previous: i64::MIN, last: last_below(&self.dataset.chunks, self.dataset.len), done: false }
    }

    /// The events of the next stored chunk of `tr` that decodes, as columns `(x, y, p, t)` borrowed from the reader's
    /// scratch storage until its next call, counted as [`Self::decode_all`] counts them; the clock epoch goes to
    /// `sink` before the traversal's first event. `None` once the index is done, after the events it misses at its
    /// end are counted lost. A chunk that fails to read or decode is counted and passed over.
    pub fn next_columns<'a, S: Sink>(&'a mut self, tr: &mut Traversal, sink: &mut S) -> Option<(&'a [u16], &'a [u16], &'a [u8], &'a [i64])> {
        if tr.done {
            return None;
        }
        let (w, h) = self.geometry.map_or((u32::MAX, u32::MAX), |g| (g.width as u32, g.height as u32));
        let (len, ce) = (self.dataset.len, self.dataset.chunk_elems);
        while tr.next < self.dataset.chunks.len() {
            let c = self.dataset.chunks[tr.next];
            tr.next += 1;
            if c.start >= len {
                self.count_past_extent(&c);
                continue;
            }
            self.counters.chunks += 1;
            // A chunk key must sit on a chunk boundary and after everything already delivered: a duplicate or an
            // overlapping reference is skipped and counted (its range is covered, or counted lost, elsewhere).
            if c.start % ce != 0 || c.start < tr.next_start {
                self.counters.bad_chunk_refs += 1;
                continue;
            }
            // elements this chunk must hold; a gap before it is also lost
            let expect = ce.min(len - c.start);
            if c.start > tr.next_start {
                self.counters.bad_chunks += 1;
                self.counters.lost_events += c.start - tr.next_start;
            }
            tr.next_start = c.start + expect;
            let last = tr.last;
            let decoded = (|| -> Result<u64, String> {
                h5::to_len(c.size as u64).and_then(|n| self.file.src.at_into(c.addr, n, &mut self.raw)).map_err(|e| e.to_string())?;
                // filter skipped for this chunk: stored raw {x:u16,y:u16,p:i16,pad:u16,t:i64}
                if c.filter_mask & 1 == 1 { self.scratch.raw(&self.raw); }
                else { self.scratch.decode(&self.raw).map_err(|e| e.0.to_string())?; }
                // libhdf5 pads an edge chunk to the full chunk size before filtering and ignores what lies beyond the
                // dataset extent; Prophesee's own files store only the valid events. Accept both, nothing else.
                deliverable(self.scratch.len() as u64, expect, ce, c.filter_mask & 1 == 1, Some(c.start) == last)
            })();
            match decoded {
                Ok(n) => {
                    announce(&mut self.announced, self.scratch.first_t(n as usize), sink);
                    let k = &mut self.counters;
                    let (geometry, polarity) = self.scratch.check(n as usize, (c.filter_mask & 1 == 1).then_some(self.raw.as_slice()), w, h, &mut tr.previous, &mut k.cd_time_regressions);
                    k.out_of_geometry += geometry;
                    k.polarity_not_binary += polarity;
                    k.events += n;
                    if n < expect {
                        k.short_chunks += 1;
                        k.short_events += expect - n;
                    }
                    return Some(self.scratch.columns(n as usize));
                }
                Err(_) => {
                    self.counters.bad_chunks += 1;
                    self.counters.lost_events += expect;
                }
            }
        }
        if tr.next_start < len {
            self.counters.bad_chunks += 1;
            self.counters.lost_events += len - tr.next_start;
        }
        tr.done = true;
        None
    }

    /// The most events one traversal can deliver, a validated bound for [`Sink::reserve_events`]: the dataset length,
    /// capped by what the stored chunks can hold (an ECF chunk at most [`ecf::MAX_EVENTS`] and the chunk shape, a raw
    /// chunk its bytes / 16), so a false length or chunk shape cannot reserve past what the file's chunks describe.
    pub fn event_bound(&self) -> usize {
        let ce = self.dataset.chunk_elems;
        // a raw chunk holds what lies in the file past its address, whatever size its index entry states
        let past = |c: &ChunkRef| (c.size as u64).min(self.file.src.size.saturating_sub(c.addr));
        let held = self.dataset.chunks.iter().fold(0u64, |a, c| a.saturating_add(if c.filter_mask & 1 == 1 { past(c) / 16 } else { ce.min(ecf::MAX_EVENTS as u64) }));
        usize::try_from(self.dataset.len.min(held)).unwrap_or(usize::MAX)
    }

    fn stored_capacity(&self) -> u64 {
        let m = self.dataset.chunk_elems.min(ecf::MAX_EVENTS as u64);
        let past = |c: &ChunkRef| self.file.src.size.saturating_sub(c.addr).min(c.size as u64);
        let (held, used) = self.dataset.chunks.iter().filter(|c| c.start < self.dataset.len).fold((0u64, 0u64), |(h, u), c| {
            let n = if c.filter_mask & 1 == 1 { past(c) / 16 } else { ecf_capacity(past(c), m).min(m) };
            (h.saturating_add(n), u.saturating_add(past(c)))
        });
        held.saturating_add(ecf_capacity(self.file.src.size.saturating_sub(used), m))
    }

    /// A chunk indexed at or past the current extent: skipped as libhdf5 does, its bytes and stored events counted (the
    /// events read from the chunk; unknown when it cannot be read). Both decode paths call it.
    fn count_past_extent(&mut self, c: &ChunkRef) {
        let k = &mut self.counters;
        k.chunks_past_extent += 1;
        k.bytes_past_extent += c.size as u64;
        let n = if c.filter_mask & 1 == 1 {
            Some(c.size as u64 / 16)
        } else {
            h5::to_len(c.size as u64).and_then(|n| self.file.src.at(c.addr, n)).ok().and_then(|raw| ecf::event_count(&raw).ok()).map(|n| n as u64)
        };
        match n {
            Some(n) => self.counters.events_past_extent += n,
            None => self.counters.past_extent_unknown_count += 1,
        }
    }

    pub fn read_all(&mut self) -> Result<(EventBatch, LossLedger), H5Error> {
        let mut batch = EventBatch::new(self.geometry());
        let workers = parallel::workers(4);
        // The measured warm-pool crossover was four-worker ECF near 4Mi events with
        // 32K+ nominal chunks. Explicit decode_all_parallel retains its requested-worker policy.
        if auto_parallel(workers, &self.dataset) {
            self.decode_all_parallel(&mut SoaSink::new(&mut batch), workers)?;
        } else { self.decode_all(&mut SoaSink::new(&mut batch))?; }
        Ok((batch, self.ledger()))
    }

    /// The size of a cut file and the end its superblock declares: its chunks past the cut are missing.
    pub fn cut(&self) -> Option<(u64, u64)> {
        self.file.cut.map(|eof| (self.file.src.size, eof))
    }

    /// What the file tells of its losses, in this reader's acquisition: chunks that failed or are missing below the
    /// extent (`Decode / CorruptPacket`, the events the extent gives them; in a cut file `Io / TruncatedStream` whose
    /// first offset is the cut, with the bytes the superblock declares past it), and chunks past the extent (`Io / Unknown`,
    /// between 0 and the events they store; unbounded when one could not be counted). A CD timestamp descent
    /// records `Decode / TimestampRegression` with unknown event loss, as EVT3 does; every event is delivered.
    pub fn ledger(&self) -> LossLedger {
        let c = &self.counters;
        let mut l = LossLedger::for_acquisition(self.acq);
        let room = self.stored_capacity().saturating_sub(c.events);
        if let (true, Some((size, eof))) = (c.bad_chunks > 0, self.cut()) {
            let room = room.saturating_add(ecf_capacity(eof - size, self.dataset.chunk_elems.min(ecf::MAX_EVENTS as u64)));
            let lost = if c.lost_events <= room { Count::exact(Unit::Events, c.lost_events) } else { Count::between(Unit::Events, 0, room).expect("0 <= n") };
            l.record_disjoint(Stage::Io, Cause::TruncatedStream, c.bad_chunks, eof - size, lost, Some(size));
        } else if c.bad_chunks > 0 {
            let lost = if c.lost_events <= room { Count::exact(Unit::Events, c.lost_events) } else { Count::between(Unit::Events, 0, room).expect("0 <= n") };
            l.record_disjoint(Stage::Decode, Cause::CorruptPacket, c.bad_chunks, 0, lost, None);
        }
        if c.short_chunks > 0 {
            let most = c.short_events.min(room - c.lost_events.min(room));
            l.record(Stage::Decode, Cause::Unknown, c.short_chunks, 0, Count::between(Unit::Events, 0, most).expect("0 <= n"), None);
        }
        if c.chunks_past_extent > 0 {
            let ev = match c.past_extent_unknown_count {
                0 => Count::between(Unit::Events, 0, c.events_past_extent).expect("0 <= n"),
                _ => Count::at_least(Unit::Events, 0),
            };
            l.record(Stage::Io, Cause::Unknown, c.chunks_past_extent, c.bytes_past_extent, ev, None);
        }
        if c.cd_time_regressions > 0 {
            l.record(Stage::Decode, Cause::TimestampRegression, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        match self.triggers {
            None | Some(Some(0)) => {}
            Some(Some(n)) => l.record_disjoint(Stage::Decode, Cause::UnsupportedEventClass, 0, 0, Count::exact(Unit::Events, n), None),
            Some(None) => l.record_disjoint(Stage::Decode, Cause::UnsupportedEventClass, 0, 0, Count::at_least(Unit::Events, 0), None),
        }
        l.anomaly(Stage::Decode, "out_of_geometry_delivered", c.out_of_geometry);
        l.anomaly(Stage::Decode, "polarity_not_binary", c.polarity_not_binary);
        l.anomaly(Stage::Decode, "bad_chunk_refs_skipped", c.bad_chunk_refs);
        l.anomaly(Stage::Decode, "declared_events_not_stored", c.short_events);
        l.anomaly(Stage::Io, "chunk_index_nodes_past_end", self.file.nodes_past_end);
        l
    }
}

fn last_below(chunks: &[ChunkRef], len: u64) -> Option<u64> {
    chunks.iter().map(|c| c.start).filter(|&s| s < len).max()
}

fn ecf_capacity(bytes: u64, m: u64) -> u64 {
    let chunk = 16 + 2 * m.div_ceil(6);
    (bytes / chunk).saturating_mul(m).saturating_add(m.min(3 * (bytes % chunk).saturating_sub(12)))
}

fn deliverable(got: u64, expect: u64, ce: u64, raw: bool, last: bool) -> Result<u64, String> {
    if got == expect || got == ce {
        Ok(expect)
    } else if got < expect && !raw && last {
        Ok(got)
    } else {
        Err(format!("chunk holds {got} events, dataset length implies {expect}"))
    }
}

fn auto_parallel(workers: usize, d: &h5::ChunkedDataset) -> bool {
    workers == 4 && d.chunks.len() >= 64
        && d.chunk_elems >= 32768 && d.len >= 64 * 65535
        && d.chunks.iter().all(|c| c.filter_mask & 1 == 0)
}

#[cfg(test)]
mod tests {
    use crate::ecf::Scratch;

    /// The geometry count runs only when a column reaches its bound. It still counts every event
    /// outside the geometry (by x alone, by y alone, by both, at the bound exactly) and none inside, and a raw chunk's
    /// polarity other than 0 or 1.
    #[test]
    fn today_s1_ecf_emit_counts_events_outside_geometry() {
        let cases: [(&[(u16, u16, i16)], (u64, u64)); 6] = [
            (&[(0, 0, 1), (639, 479, 0)], (0, 0)),
            (&[(640, 10, 1), (5, 5, 0)], (1, 0)),
            (&[(10, 480, 0)], (1, 0)),
            (&[(700, 500, 1), (640, 0, 0), (0, 480, 1), (1, 1, 1)], (3, 0)),
            (&[(1, 1, -1), (1, 1, 2), (2, 2, 1)], (0, 2)),
            (&[], (0, 0)),
        ];
        for (events, want) in cases {
            let raw: Vec<u8> = events.iter().enumerate().flat_map(|(i, &(x, y, p))| [&x.to_le_bytes()[..], &y.to_le_bytes(), &p.to_le_bytes(), &[0; 2], &(i as i64).to_le_bytes()].concat()).collect();
            let mut s = Scratch::default();
            s.raw(&raw);
            let mut got = 0;
            let mut previous = i64::MIN;
            let mut regressions = 0;
            let counts = s.emit(events.len(), Some(&raw), 640, 480, &mut unievent_core::Each(|_, _, _, _| got += 1), &mut previous, &mut regressions);
            assert_eq!(counts, want, "{events:?}: events outside 640 x 480 and polarities other than 0 or 1");
            assert_eq!(got, events.len(), "{events:?}: events delivered");
        }
    }
}
