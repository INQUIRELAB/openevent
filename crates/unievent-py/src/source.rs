//! Chunk sources: a reader, a decoder and a sink behind one pull interface.
//!
//! RAW, `.dat` and AEDAT4 readers produce chunks in the calling thread by default. Explicit AEDAT4
//! prefetch and HDF5 streams use workers with bounded channels. Closing those streams
//! makes the worker's next send unwind out of the reader with a private panic payload caught at its
//! thread's top, so an abandoned read stops instead of finishing the file.

use crate::buf::{stitch, ChunkData, Layout, Piece, Vecs};
use crate::sinks::{OutSink, Trig};
use std::fs::File;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use unievent_core::{ClockEpoch, Sink, Timestamp};
use unievent_evidence::LossLedger;
use unievent_raw::dat::DatReader;
use unievent_raw::RawReader;

pub trait ChunkSource: Send {
    /// The next decoded chunk, or `None` at the end. A chunk may be empty (a live source that waited).
    fn next(&mut self) -> Result<Option<ChunkData>, String>;
    /// The ledger of what has been read, when this source can tell before its end.
    fn ledger(&self) -> Option<LossLedger>;
    /// The ledger after the end (every source can tell then).
    fn final_ledger(&mut self) -> Option<LossLedger> {
        self.ledger()
    }
    fn cancel(&mut self) -> Option<LossLedger> {
        self.ledger()
    }
    fn bytes_read(&self) -> u64 {
        0
    }
    /// A live source: it can return an empty chunk after waiting, and a partial window is flushed when it idles.
    fn is_live(&self) -> bool {
        false
    }
    fn detach(&mut self) {}
    /// Triggers seen since the last call.
    fn take_triggers(&mut self) -> Vec<Trig>;
    /// Everything left as one chunk.
    fn read_all(&mut self, layout: Layout, geometry: (u16, u16)) -> Result<ChunkData, String> {
        let mut pieces = Vec::new();
        while let Some(c) = self.next()? {
            crate::signals::checkpoint();
            if c.len() > 0 {
                pieces.push(Piece::whole(Arc::new(c)));
            }
        }
        if pieces.is_empty() {
            return Ok(Vecs::new(layout, 0).seal(true, geometry));
        }
        let one = stitch(&pieces, layout, geometry);
        Ok(match Arc::try_unwrap(one.data) {
            Ok(d) => d,
            // a single piece that is still shared cannot be taken apart: copy it
            Err(shared) => {
                let mut v = Vecs::new(layout, shared.len());
                shared.copy_range_to(0, shared.len(), &mut v);
                v.seal(shared.mono, geometry)
            }
        })
    }
}

/// Events per decode chunk to size the next buffer from the last one.
fn estimate(n: usize) -> usize {
    n + n / 8 + 1024
}

/// Seals count slices during decoding, including vectors split exactly at the count boundary.
/// The decoder writes each event into its final owner rather than stitching decoded chunks later.
struct CountingSink<O: OutSink> {
    out: O,
    target: Option<usize>,
    ready: std::collections::VecDeque<ChunkData>,
    triggers: Vec<Trig>,
}

impl<O: OutSink> CountingSink<O> {
    fn emit(&mut self, cap: usize) {
        self.triggers.extend(self.out.drain_triggers());
        if self.out.count() > 0 { self.ready.push_back(self.out.take(cap)); }
    }
}

impl<O: OutSink> Sink for CountingSink<O> {
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.out.cd(x, y, p, t);
        if self.target.is_some_and(|n| self.out.count() == n) {
            self.emit(self.target.unwrap());
        }
    }
    #[inline(always)]
    fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        let Some(target) = self.target else { return self.out.cd_vector(x,y,p,t,mask) };
        while mask != 0 {
            let room = target - self.out.count();
            let count = mask.count_ones() as usize;
            if count <= room {
                self.out.cd_vector(x,y,p,t,mask);
                if count == room { self.emit(target); }
                break;
            }
            let mut low = 0;
            for _ in 0..room {
                let bit = mask & mask.wrapping_neg();
                low |= bit;
                mask &= mask - 1;
            }
            self.out.cd_vector(x,y,p,t,low);
            self.emit(target);
        }
    }
    #[inline(always)]
    fn cd_slots(&mut self, n: usize) -> Option<&mut [unievent_core::EventCD]> {
        let n = self.target.map_or(n, |t| n.min(t - self.out.count())).min(1024);
        self.out.cd_slots(n)
    }
    #[inline(always)]
    fn cd_commit(&mut self, k: usize) {
        unsafe { self.cd_commit_written(k, false) };
    }
    #[inline(always)]
    unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
        if ordered { unsafe { self.out.cd_commit_written(k, true) } } else { self.out.cd_commit(k) }
        if self.target.is_some_and(|n| self.out.count() == n) {
            self.emit(self.target.unwrap());
        }
    }
    #[inline(always)]
    fn cd_spare(&mut self, n: usize) -> Option<unievent_core::CdSpare<'_>> {
        if self.target.is_some() { return None; }
        self.out.cd_spare(n)
    }
    fn trigger(&mut self,t:Timestamp,id:u8,value:bool) { self.out.trigger(t,id,value) }
    fn others(&mut self,t:Timestamp,s:u16,v:u32) { self.out.others(t,s,v) }
    fn clock_epoch(&mut self,e:ClockEpoch,t:Timestamp) { self.out.clock_epoch(e,t) }
    fn flush(&mut self) { self.out.flush(); }
}

pub struct RawSrc<O: OutSink> {
    pub rd: RawReader<File>,
    out: Option<CountingSink<O>>,
    target: Option<usize>,
    eof: bool,
    trig: Vec<Trig>,
    geometry: (u16,u16),
}

impl<O: OutSink> RawSrc<O> {
    pub fn new(rd: RawReader<File>, geometry: (u16,u16), target: Option<usize>) -> Self {
        Self { rd, out: None, target, eof:false, trig:Vec::new(),geometry }
    }
}

impl<O: OutSink> ChunkSource for RawSrc<O> {
    fn next(&mut self) -> Result<Option<ChunkData>,String> {
        let (geometry, target) = (self.geometry, self.target);
        let out = self.out.get_or_insert_with(|| CountingSink { out: O::create(geometry, target.unwrap_or(1<<16)), target,
            ready: std::collections::VecDeque::new(), triggers: Vec::new() });
        loop {
            if let Some(c) = out.ready.pop_front() { return Ok(Some(c)); }
            if self.eof { return Ok(None); }
            if !self.rd.next_chunk(&mut SignalSink::new(&mut *out)).map_err(|e| crate::io_message(e, ""))? { self.eof = true; }
            self.trig.append(&mut out.triggers);
            self.trig.extend(out.out.drain_triggers());
            if out.target.is_none() || self.eof {
                out.emit(estimate(out.out.count()));
            }
        }
    }
    fn ledger(&self) -> Option<LossLedger> { Some(self.rd.ledger()) }
    fn bytes_read(&self) -> u64 { self.rd.payload_bytes_read() }
    fn detach(&mut self) {
        if let Some(o) = self.out.as_mut() {
            o.out.detach();
        }
    }
    fn take_triggers(&mut self) -> Vec<Trig> { std::mem::take(&mut self.trig) }
    fn read_all(&mut self,_layout:Layout,_geometry:(u16,u16)) -> Result<ChunkData,String> {
        let mut out = O::create_whole(self.geometry, 1 << 16);
        if let Some(n) = self.rd.event_bound() {
            out.reserve_region(n);
        }
        self.rd.decode_all(&mut SignalSink::new(&mut out)).map_err(|e| crate::io_message(e, ""))?;
        self.eof = true;
        self.trig.extend(out.drain_triggers());
        Ok(out.take(0))
    }
}

pub struct DatSrc<O: OutSink> {
    pub rd: DatReader<File>,
    out: Option<O>,
    geometry: (u16, u16),
    eof: bool,
    est: usize,
    trig: Vec<Trig>,
}

impl<O: OutSink> DatSrc<O> {
    pub fn new(rd: DatReader<File>, geometry: (u16, u16)) -> Self {
        DatSrc { rd, out: None, geometry, eof: false, est: 1 << 16, trig: Vec::new() }
    }
}

impl<O: OutSink> ChunkSource for DatSrc<O> {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        let geometry = self.geometry;
        let out = self.out.get_or_insert_with(|| O::create(geometry, 1 << 16));
        loop {
            if self.eof {
                return Ok(None);
            }
            if !self.rd.next_chunk(&mut SignalSink::new(&mut *out)).map_err(|e| crate::io_message(e, ""))? {
                self.eof = true;
            }
            self.trig.extend(out.drain_triggers());
            let n = out.count();
            if n > 0 {
                self.est = estimate(n);
                return Ok(Some(out.take(self.est)));
            }
        }
    }
    fn detach(&mut self) {
        if let Some(o) = self.out.as_mut() {
            o.detach();
        }
    }
    fn ledger(&self) -> Option<LossLedger> {
        Some(self.rd.ledger())
    }
    fn bytes_read(&self) -> u64 {
        self.rd.payload_bytes_read()
    }
    fn take_triggers(&mut self) -> Vec<Trig> {
        std::mem::take(&mut self.trig)
    }
    fn read_all(&mut self, _layout: Layout, geometry: (u16, u16)) -> Result<ChunkData, String> {
        // Like RAW, DAT uses its specialized whole-file sink. The generic implementation would retain
        // every decoded chunk and stitch them once more merely to produce the whole-file result.
        let mut out = O::create_whole(geometry, 1 << 16);
        self.rd.decode_all(&mut SignalSink::new(&mut out)).map_err(|e| crate::io_message(e, ""))?;
        self.eof = true;
        self.trig.extend(out.drain_triggers());
        Ok(out.take(0))
    }
}

/// Inline AEDAT4 reader, optionally batching consecutive packets. The default needs no worker or channel.
pub struct AedatSrc<O: OutSink> {
    rd: unievent_aedat::Aedat4Reader,
    stream: unievent_aedat::StreamInfo,
    index: usize,
    batch_target: usize,
    byte_target: u64,
    stored: u64,
    out: O,
    trig: Vec<Trig>,
    /// A file with no timed packet ran its (empty) traversal, which counts the stream's untimed table entries.
    begun: bool,
}

impl<O: OutSink> AedatSrc<O> {
    /// With no timed packet, `decode_packet` never starts a traversal: `decode_stream` still counts what it skips.
    fn begin_empty(&mut self) -> Result<(), String> {
        if !self.begun && self.rd.packets.is_empty() {
            self.rd.decode_stream(&self.stream, &mut SignalSink::new(&mut self.out)).map_err(|e| crate::io_message(e, ""))?;
        }
        self.begun = true;
        Ok(())
    }

    pub fn open(path: &str, name: Option<&str>, geometry: (u16,u16), index: Option<&unievent_aedat::Aedat4Index>) -> Result<Self,String> {
        let rd = match index {
            Some(index) => unievent_aedat::Aedat4Reader::reopen(path, index),
            None => unievent_aedat::Aedat4Reader::open(path),
        }.map_err(|e| crate::io_message(e, path))?;
        let stream = rd.event_stream(name).map_err(|e| format!("{path}: {e}"))?.clone();
        Ok(Self::from_reader(rd, stream, geometry))
    }

    pub fn from_reader(rd: unievent_aedat::Aedat4Reader, stream: unievent_aedat::StreamInfo, geometry: (u16, u16)) -> Self {
        Self { rd, stream, index: 0, batch_target: 1, byte_target: 0, stored: 0, out: O::create(geometry, 0), trig: Vec::new(), begun: false }
    }

    pub fn with_batch_target(mut self, target: usize) -> Self {
        self.batch_target = target.max(1);
        self.byte_target = 0;
        self
    }

    pub fn with_byte_target(mut self, bytes: usize) -> Self {
        self.batch_target = usize::MAX;
        self.byte_target = (bytes as u64).max(1);
        self
    }
}

impl<O: OutSink> ChunkSource for AedatSrc<O> {
    fn next(&mut self) -> Result<Option<ChunkData>,String> {
        self.begin_empty()?;
        if self.index == 0 && self.out.count() == 0 {
            self.out.reserve_events(1 << 16);
        }
        while self.index < self.rd.packets.len() {
            let packet = self.rd.packets[self.index];
            self.rd.decode_packet(self.index, &self.stream, &mut SignalSink::new(&mut self.out)).map_err(|e| crate::io_message(e, ""))?;
            self.index += 1;
            self.trig.extend(self.out.drain_triggers());
            if packet.stream == self.stream.id { self.stored += packet.size as u64; }
            let n = self.out.count();
            if n >= self.batch_target || self.byte_target > 0 && n > 0 && self.stored >= self.byte_target {
                self.stored = 0;
                return Ok(Some(self.out.take(estimate(n).max(1 << 16))));
            }
        }
        Ok(if self.out.count() > 0 { Some(self.out.take(1 << 16)) } else { None })
    }
    fn ledger(&self) -> Option<LossLedger> { Some(self.rd.ledger()) }
    fn bytes_read(&self) -> u64 {
        if self.index == self.rd.packets.len() { self.rd.file_size }
        else { self.rd.packets[..self.index].iter().map(|p| p.size as u64).sum() }
    }
    fn take_triggers(&mut self) -> Vec<Trig> { std::mem::take(&mut self.trig) }
    fn read_all(&mut self, _layout: Layout, geometry: (u16,u16)) -> Result<ChunkData,String> {
        let mut out;
        if !self.begun && self.index == 0 {
            // the reader's own traversal: one capacity hint, its threads for a large stream, the rows written in place
            self.begun = true;
            out = O::create(geometry, 0);
            self.rd.decode_stream(&self.stream, &mut SignalSink::new(&mut out)).map_err(|e| crate::io_message(e, ""))?;
            self.index = self.rd.packets.len();
        } else {
            self.begin_empty()?;
            out = O::create(geometry, self.rd.packets[self.index..].iter().filter_map(|p| p.elements).filter(|&n| n>0).map(|n| n as usize).sum());
            while self.index < self.rd.packets.len() {
                self.rd.decode_packet(self.index, &self.stream, &mut SignalSink::new(&mut out)).map_err(|e| crate::io_message(e, ""))?;
                self.index += 1;
            }
        }
        self.trig.extend(out.drain_triggers());
        Ok(out.take(0))
    }
}

/// HDF5 streams keep their bounded worker; an untouched whole-file read writes into one final owner.
pub struct Hdf5Src<O: OutSink> {
    path: String,
    geometry: (u16, u16),
    file_size: u64,
    worker: Option<Worker>,
    ledger: Option<LossLedger>,
    bytes: u64,
    trig: Vec<Trig>,
    finished: bool,
    out: std::marker::PhantomData<O>,
}

impl<O: OutSink> Hdf5Src<O> {
    pub fn new(path: String, geometry: (u16, u16)) -> Self {
        let file_size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        Self { path, geometry, file_size, worker: None, ledger: None, bytes: 0,
            trig: Vec::new(), finished: false, out: std::marker::PhantomData }
    }

    /// Stream construction starts the original worker immediately, retaining cancellation accounting.
    pub fn into_stream(mut self) -> Result<Self, String> {
        self.worker()?;
        Ok(self)
    }

    fn worker(&mut self) -> Result<&mut Worker, String> {
        if self.worker.is_none() {
            let path = self.path.clone();
            let size = self.file_size;
            self.worker = Some(Worker::spawn_reader::<O, _>(self.geometry, 1 << 15, 2, move |sink| {
                let mut rd = crate::hdf5_io::Hdf5Reader::open(&path).map_err(|e| e.to_string())?;
                cancellable(|| rd.decode_all(sink).map_err(|e| e.to_string()))?;
                Ok((Some(rd.ledger()), size))
            })?);
        }
        Ok(self.worker.as_mut().unwrap())
    }
}

impl<O: OutSink> ChunkSource for Hdf5Src<O> {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        if self.finished { return Ok(None); }
        self.worker()?.next()
    }
    fn ledger(&self) -> Option<LossLedger> {
        match &self.worker {
            Some(worker) => worker.ledger(),
            None => self.ledger.clone(),
        }
    }
    fn final_ledger(&mut self) -> Option<LossLedger> {
        match &mut self.worker {
            Some(worker) => worker.final_ledger(),
            None => self.ledger.clone(),
        }
    }
    fn cancel(&mut self) -> Option<LossLedger> {
        self.finished = true;
        match &mut self.worker {
            Some(worker) => worker.cancel(),
            None => self.ledger.clone(),
        }
    }
    fn bytes_read(&self) -> u64 {
        match &self.worker {
            Some(worker) => worker.bytes_read(),
            None => self.bytes,
        }
    }
    fn take_triggers(&mut self) -> Vec<Trig> {
        match &mut self.worker {
            Some(worker) => worker.take_triggers(),
            None => std::mem::take(&mut self.trig),
        }
    }
    fn read_all(&mut self, layout: Layout, geometry: (u16, u16)) -> Result<ChunkData, String> {
        if let Some(worker) = &mut self.worker {
            return worker.read_all(layout, geometry);
        }
        if self.finished {
            return Ok(Vecs::new(layout, 0).seal(true, geometry));
        }
        self.finished = true;
        let mut rd = crate::hdf5_io::Hdf5Reader::open(&self.path).map_err(|e| e.to_string())?;
        let mut out = O::create_whole(self.geometry, 0);
        out.reserve_whole_hint(rd.event_bound());
        rd.decode_all(&mut out).map_err(|e| e.to_string())?;
        self.trig.extend(out.drain_triggers());
        self.ledger = Some(rd.ledger());
        self.bytes = self.file_size;
        Ok(out.take(0))
    }
}

#[cfg(feature = "test-seams")]
pub struct Paced(pub Box<dyn ChunkSource>, pub Vec<u64>, pub u64);

#[cfg(feature = "test-seams")]
impl ChunkSource for Paced {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        let p = &self.1;
        let us = if p.len() == 3 && p[2] > 0 && self.2 % p[2] == p[2] - 1 { p[1] } else { p[0] };
        self.2 += 1;
        if us > 0 {
            std::thread::sleep(Duration::from_micros(us));
        }
        self.0.next()
    }
    fn detach(&mut self) {
        self.0.detach();
    }
    fn ledger(&self) -> Option<LossLedger> {
        self.0.ledger()
    }
    fn final_ledger(&mut self) -> Option<LossLedger> {
        self.0.final_ledger()
    }
    fn bytes_read(&self) -> u64 {
        self.0.bytes_read()
    }
    fn take_triggers(&mut self) -> Vec<Trig> {
        self.0.take_triggers()
    }
    fn read_all(&mut self, layout: Layout, geometry: (u16, u16)) -> Result<ChunkData, String> {
        self.0.read_all(layout, geometry)
    }
}

pub struct SlabSrc {
    inner: Box<dyn ChunkSource>,
    cursor: crate::slab::Cursor,
    held: std::collections::VecDeque<(ChunkData, usize, usize, Instant)>,
    ready: std::collections::VecDeque<(ChunkData, Instant)>,
    failed: Option<String>,
    pulls: [Duration; 8],
    at: usize,
    eof: bool,
}

impl SlabSrc {
    pub fn new(inner: Box<dyn ChunkSource>, k: usize) -> Self {
        SlabSrc { inner, cursor: crate::slab::Cursor::new(k), held: Default::default(), ready: Default::default(), failed: None, pulls: [Duration::ZERO; 8], at: 0, eof: false }
    }

    fn release_front(&mut self) {
        if let Some((c, _, _, t)) = self.held.pop_front() {
            self.ready.push_back((c, t));
        }
    }

    fn close_retired(&mut self) {
        let cur = self.cursor.current();
        while let Some(&(_, i, _, _)) = self.held.front() {
            if Some(i) == cur {
                break;
            }
            crate::slab::seal(i, None);
            while self.held.front().is_some_and(|h| h.1 == i) {
                self.release_front();
            }
        }
    }

    fn retire(&mut self) {
        if let Some(i) = self.cursor.current().filter(|_| !self.eof && !self.held.is_empty()) {
            crate::slab::retired_early(i, self.held.iter().filter(|h| h.1 == i).map(|h| h.2).max());
            self.cursor.retire();
            crate::slab::timed(7, || crate::slab::scoped(&mut self.cursor, || self.inner.detach()));
        }
        while let Some(&(_, i, _, _)) = self.held.front() {
            crate::slab::seal(i, None);
            while self.held.front().is_some_and(|h| h.1 == i) {
                self.release_front();
            }
        }
    }
}

impl ChunkSource for SlabSrc {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        loop {
            if let Some((c, _t)) = self.ready.pop_front() {
                #[cfg(feature = "test-seams")]
                crate::slab::held_for(_t.elapsed());
                return Ok(Some(c));
            }
            if let Some(e) = self.failed.take() {
                return Err(e);
            }
            if self.eof {
                return Ok(None);
            }
            if let Some(h) = self.held.front() {
                let est = self.pulls.iter().max().copied().unwrap_or_default();
                if self.inner.is_live() || h.3.elapsed() + est > crate::slab::deadline() {
                    self.retire();
                    continue;
                }
            }
            let t0 = Instant::now();
            let r = crate::slab::timed(4, || crate::slab::scoped(&mut self.cursor, || self.inner.next()));
            self.pulls[self.at % 8] = t0.elapsed();
            self.at += 1;
            match r {
                Err(e) => {
                    self.eof = true;
                    self.failed = Some(e);
                    self.retire();
                }
                Ok(None) => {
                    self.eof = true;
                    self.retire();
                }
                Ok(Some(c)) => match c.slab_end() {
                    Some((i, end)) => {
                        self.held.push_back((c, i, end, Instant::now()));
                        self.close_retired();
                    }
                    None => {
                        self.retire();
                        self.ready.push_back((c, Instant::now()));
                    }
                },
            }
        }
    }
    fn ledger(&self) -> Option<LossLedger> {
        self.inner.ledger()
    }
    fn final_ledger(&mut self) -> Option<LossLedger> {
        self.inner.final_ledger()
    }
    fn cancel(&mut self) -> Option<LossLedger> {
        self.inner.cancel()
    }
    fn bytes_read(&self) -> u64 {
        self.inner.bytes_read()
    }
    fn is_live(&self) -> bool {
        self.inner.is_live()
    }
    fn take_triggers(&mut self) -> Vec<Trig> {
        self.inner.take_triggers()
    }
    fn read_all(&mut self, layout: Layout, geometry: (u16, u16)) -> Result<ChunkData, String> {
        self.inner.read_all(layout, geometry)
    }
}

// ---- worker threads ----

enum Msg {
    Chunk(ChunkData),
    Triggers(Vec<Trig>),
    Done(Result<(Option<LossLedger>, u64), String>),
}

/// The payload of the unwind that stops an abandoned worker.
struct Cancelled;

/// A sink for a worker: collects like `O` and sends a chunk at every flush once it holds `target` events.
pub struct ChunkingSink<O: OutSink> {
    out: O,
    tx: SyncSender<Msg>,
    target: usize,
    est: usize,
}

impl<O: OutSink> ChunkingSink<O> {
    fn send(&mut self, m: Msg) {
        if self.tx.send(m).is_err() {
            resume_unwind(Box::new(Cancelled));
        }
    }
    fn emit(&mut self) {
        let t = self.out.drain_triggers();
        if !t.is_empty() {
            self.send(Msg::Triggers(t));
        }
        let n = self.out.count();
        if n > 0 {
            self.est = estimate(n);
            let c = self.out.take(self.est);
            self.send(Msg::Chunk(c));
        }
    }
}

impl<O: OutSink> Sink for ChunkingSink<O> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        self.out.cd_vector(x0, y, p, t, mask)
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.out.cd(x, y, p, t)
    }
    // the chunk's own paths; the capacity hint is not passed on, the chunks being smaller than the file
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        self.out.cd_columns(xs, ys, ps, ts)
    }
    fn cd_spare(&mut self, n: usize) -> Option<unievent_core::CdSpare<'_>> {
        self.out.cd_spare(n)
    }
    fn cd_slots(&mut self, n: usize) -> Option<&mut [unievent_core::EventCD]> {
        self.out.cd_slots(n)
    }
    fn cd_commit(&mut self, k: usize) {
        self.out.cd_commit(k)
    }
    unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
        unsafe { self.out.cd_commit_written(k, ordered) }
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        self.out.trigger(t, id, value)
    }
    fn others(&mut self, t: Timestamp, s: u16, v: u32) {
        self.out.others(t, s, v)
    }
    fn clock_epoch(&mut self, e: ClockEpoch, t: Timestamp) {
        self.out.clock_epoch(e, t)
    }
    fn flush(&mut self) {
        self.out.flush();
        if self.out.count() >= self.target {
            self.emit();
        }
    }
}

/// A source run on a worker thread.
pub struct Worker {
    creator_pid: u32,
    rx: Option<Receiver<Msg>>,
    handle: Option<JoinHandle<()>>,
    ledger: Option<LossLedger>,
    bytes: u64,
    trig: Vec<Trig>,
    finished: bool,
    verdict: Arc<Mutex<Option<LossLedger>>>,
}

impl Worker {
    /// Runs `work` on a thread with a sink collecting `O` chunks of about `target` events; `work` returns the
    /// ledger and the bytes read. `depth` chunks may be in flight.
    pub fn spawn_reader<O, F>(geometry: (u16, u16), target: usize, depth: usize, work: F) -> Result<Worker, String>
    where
        O: OutSink,
        F: FnOnce(&mut ChunkingSink<O>) -> Result<(Option<LossLedger>, u64), String> + Send + 'static,
    {
        let (tx, rx) = sync_channel::<Msg>(depth.max(1));
        let verdict = Arc::new(Mutex::new(None));
        let result = verdict.clone();
        let handle = std::thread::Builder::new()
            .name("event-vision-sdk-reader".into())
            .spawn(move || {
                let mut sink = ChunkingSink { out: O::create(geometry, target + target / 4), tx, target, est: target };
                let r = catch_unwind(AssertUnwindSafe(|| work(&mut sink)));
                match r {
                    Ok(res) => {
                        if let Ok((l, _)) = &res {
                            *result.lock().unwrap_or_else(|e| e.into_inner()) = l.clone();
                        }
                        // the tail of the last packet, then the verdict
                        let res = catch_unwind(AssertUnwindSafe(|| {
                            sink.emit();
                        }))
                        .map_err(|_| "cancelled".to_string())
                        .and(res);
                        let _ = sink.tx.send(Msg::Done(res));
                    }
                    Err(p) if p.is::<Cancelled>() => {}
                    Err(p) => {
                        let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "reader panicked".into());
                        let _ = sink.tx.send(Msg::Done(Err(format!("reader panicked: {why}"))));
                    }
                }
            })
            .map_err(|e| format!("spawn reader thread: {}", crate::io_message(e, "")))?;
        Ok(Worker { creator_pid: std::process::id(), rx: Some(rx), handle: Some(handle), ledger: None, bytes: 0, trig: Vec::new(), finished: false, verdict })
    }

    /// Runs any other source on a thread, `depth` chunks ahead.
    pub fn prefetch(mut src: Box<dyn ChunkSource>, depth: usize) -> Result<Worker, String> {
        let (tx, rx) = sync_channel::<Msg>(depth.max(1));
        let verdict = Arc::new(Mutex::new(None));
        let result = verdict.clone();
        let handle = std::thread::Builder::new()
            .name("event-vision-sdk-prefetch".into())
            .spawn(move || loop {
                match src.next() {
                    Ok(Some(c)) => {
                        *result.lock().unwrap_or_else(|e| e.into_inner()) = src.ledger();
                        let t = src.take_triggers();
                        if !t.is_empty() && tx.send(Msg::Triggers(t)).is_err() {
                            return;
                        }
                        if tx.send(Msg::Chunk(c)).is_err() {
                            return;
                        }
                    }
                    Ok(None) => {
                        let t = src.take_triggers();
                        if !t.is_empty() && tx.send(Msg::Triggers(t)).is_err() {
                            return;
                        }
                        let l = src.final_ledger();
                        *result.lock().unwrap_or_else(|e| e.into_inner()) = l.clone();
                        let _ = tx.send(Msg::Done(Ok((l, src.bytes_read()))));
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(Msg::Done(Err(e)));
                        return;
                    }
                }
            })
            .map_err(|e| format!("spawn prefetch thread: {}", crate::io_message(e, "")))?;
        Ok(Worker { creator_pid: std::process::id(), rx: Some(rx), handle: Some(handle), ledger: None, bytes: 0, trig: Vec::new(), finished: false, verdict })
    }

    fn join(&mut self) {
        if self.creator_pid != std::process::id() {
            // Channel destruction can lock inherited synchronization, and joining a
            // vanished thread is invalid. The child abandons only its inherited copy.
            if let Some(rx) = self.rx.take() { std::mem::forget(rx); }
            if let Some(handle) = self.handle.take() { std::mem::forget(handle); }
            return;
        }
        self.rx = None;
        // A terminal message or disconnect leaves only thread teardown. Join it directly:
        // polling after Done can add 10 ms depending on which thread runs after the send.
        // Cancellation still checks signals while the worker finishes its current callback.
        while !self.finished && self.handle.as_ref().is_some_and(|handle| !handle.is_finished()) {
            crate::signals::checkpoint();
            std::thread::sleep(Duration::from_millis(10));
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // dropping the receiver makes the worker's next send fail and unwind out of its reader
        self.join();
    }
}

impl ChunkSource for Worker {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        if self.creator_pid != std::process::id() {
            return Err("open the stream after fork".into());
        }
        loop {
            let Some(rx) = &self.rx else { return Ok(None) };
            let timeout = Duration::from_millis(100);
            #[cfg(feature = "test-seams")]
            let received = crate::test_control::receive(rx, timeout);
            #[cfg(not(feature = "test-seams"))]
            let received = rx.recv_timeout(timeout);
            match received {
                Ok(Msg::Chunk(c)) => return Ok(Some(c)),
                Ok(Msg::Triggers(t)) => self.trig.extend(t),
                Ok(Msg::Done(r)) => {
                    self.finished = true;
                    self.join();
                    return match r {
                        Ok((l, b)) => {
                            self.ledger = l;
                            self.bytes = b;
                            Ok(None)
                        }
                        Err(e) => Err(e),
                    };
                }
                Err(RecvTimeoutError::Timeout) => { crate::signals::checkpoint(); continue; },
                Err(RecvTimeoutError::Disconnected) => {
                    self.finished = true;
                    self.join();
                    return Err("reader thread ended without a verdict".into());
                }
            }
        }
    }
    fn cancel(&mut self) -> Option<LossLedger> {
        if self.creator_pid != std::process::id() {
            self.join();
            return None;
        }
        self.join();
        self.ledger().or_else(|| self.verdict.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }
    fn ledger(&self) -> Option<LossLedger> {
        self.ledger.clone()
    }
    fn bytes_read(&self) -> u64 {
        self.bytes
    }
    fn take_triggers(&mut self) -> Vec<Trig> {
        std::mem::take(&mut self.trig)
    }
}

/// Catch only the private cancellation unwind while the reader is still alive, so its partial accounting survives.
pub fn cancellable(f: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) if p.is::<Cancelled>() => Ok(()),
        Err(p) => resume_unwind(p),
    }
}

/// Keeps long native decode callbacks interruptible without changing their optimized
/// column/slot paths. Only a calling thread inside `signals::run` polls Python.
struct SignalSink<'a, S: Sink> {
    inner: &'a mut S,
    remaining: usize,
}

impl<'a, S: Sink> SignalSink<'a, S> {
    fn new(inner: &'a mut S) -> Self { Self { inner, remaining: 4096 } }
    fn tick(&mut self, rows: usize) { tick(&mut self.remaining, rows); }
}

fn tick(remaining: &mut usize, rows: usize) {
    if rows >= *remaining {
        crate::signals::checkpoint();
        *remaining = 4096;
    } else { *remaining -= rows; }
}

impl<S: Sink> Sink for SignalSink<'_, S> {
    fn places_marks_back(&self) -> bool { self.inner.places_marks_back() }
    fn mark_back(&mut self, back: usize, mark: unievent_core::sink::RowMark) { self.tick(1); self.inner.mark_back(back, mark); }
    fn coalesces_flushes(&self) -> bool { self.inner.coalesces_flushes() }
    fn reserve_events(&mut self, n: usize) { self.inner.reserve_events(n); }
    fn reserve_bound(&mut self, n: usize) { self.inner.reserve_bound(n); }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.tick(1); self.inner.cd(x, y, p, t);
    }
    fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        self.tick(mask.count_ones() as usize); self.inner.cd_vector(x, y, p, t, mask);
    }
    fn cd_columns(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[Timestamp]) {
        self.tick(t.len()); self.inner.cd_columns(x, y, p, t);
    }
    fn cd_spare(&mut self, n: usize) -> Option<unievent_core::CdSpare<'_>> {
        let spare = self.inner.cd_spare(n)?;
        tick(&mut self.remaining, spare.room());
        Some(spare)
    }
    fn cd_slots(&mut self, n: usize) -> Option<&mut [unievent_core::EventCD]> {
        self.inner.cd_slots(n)
    }
    fn cd_commit(&mut self, n: usize) {
        self.inner.cd_commit(n);
        self.tick(n);
    }
    unsafe fn cd_commit_written(&mut self, n: usize, ordered: bool) {
        unsafe { self.inner.cd_commit_written(n, ordered) };
        self.tick(n);
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) { self.tick(1); self.inner.trigger(t, id, value); }
    fn others(&mut self, t: Timestamp, source: u16, value: u32) { self.tick(1); self.inner.others(t, source, value); }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: Timestamp) { self.inner.clock_epoch(epoch, t); }
    fn flush(&mut self) { crate::signals::checkpoint(); self.inner.flush(); }
}

#[cfg(test)]
mod signal_sink_tests {
    use super::*;
    use unievent_core::EventCD;

    struct Sinkless(Vec<EventCD>, bool);
    impl Sink for Sinkless {
        fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, _: u32) {}
        fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
            if !self.1 { return None; }
            self.0.resize(n, EventCD::default());
            Some(&mut self.0[..n])
        }
        fn cd_commit(&mut self, _: usize) {}
        fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
        fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
        fn flush(&mut self) {}
    }

    #[test]
    fn refused_loans_count_no_rows_toward_the_signal_poll() {
        let mut refusing = Sinkless(Vec::new(), false);
        let mut sink = SignalSink::new(&mut refusing);
        for _ in 0..8 {
            assert!(sink.cd_slots(4096).is_none());
            assert!(sink.cd_spare(1000).is_none());
        }
        assert_eq!(sink.remaining, 4096, "a refused loan must not count rows: it made every per-event decode word poll signals");
        sink.cd(0, 0, 0, 0);
        assert_eq!(sink.remaining, 4095);
        let mut lending = Sinkless(Vec::new(), true);
        let mut sink = SignalSink::new(&mut lending);
        assert_eq!(sink.cd_slots(100).map(|s| s.len()), Some(100));
        assert_eq!(sink.remaining, 4096, "a loan must count only the rows committed from it");
        sink.cd_commit(40);
        assert_eq!(sink.remaining, 4056, "committed rows count toward the poll");
        unsafe { sink.cd_commit_written(10, true) };
        assert_eq!(sink.remaining, 4046, "committed rows count toward the poll");
    }

    #[test]
    fn today_raw_streams_lend_record_slots_up_to_their_count_target() {
        let mut c = CountingSink { out: crate::sinks::AosOut::create((640, 480), 16), target: Some(10), ready: Default::default(), triggers: Vec::new() };
        assert_eq!(c.cd_slots(4096).map(|s| s.len()), Some(10), "STREAM_MUST_LEND_SLOTS_UP_TO_ITS_COUNT_TARGET");
        c.cd_commit(10);
        assert_eq!((c.ready.len(), c.out.count()), (1, 0), "a full count slice is sealed at its commit");
        c.target = None;
        assert!(c.cd_slots(4096).is_some_and(|s| (1..=4096).contains(&s.len())), "STREAM_MUST_LEND_SLOTS_UP_TO_ITS_COUNT_TARGET");
    }
}
