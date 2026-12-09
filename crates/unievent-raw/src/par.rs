//! Whole-file EVT 2.0 decode on several threads (`RawReader::decode_all` on an opened file). After a serial head that
//! sets the decoder's base, the rest of the file, from the first word the head has not finished, is cut into ranges of
//! whole words. Phase A scans every range at once
//! for its counts and TIME_HIGHs ([`Evt2Decoder::span`]); the calling thread chains them in source order from the
//! head's state, giving each range its entry state and its rows of one loan. Phase B decodes every range at once from
//! its entry state into its rows ([`Evt2Decoder::fill_rows`]). The rows count, and the counters merge, only when every
//! range wrote exactly its rows and ended in the state the chain gave it; otherwise nothing counts and the rest is
//! decoded serially from the head's end. A range with a trigger or OTHERS word, or a TIME_HIGH that steps back
//! without wrapping, sends the rest serial: the marks and clock epochs those deliver sit at rows a sink places itself.

use crate::{RawError, RawReader};
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};
use unievent_core::sink::AosBatch;
use unievent_core::{Each, EventCD, Filled, RowMark, RowRange, Sink};
use unievent_evt::evt3::{Evt3Highs, Evt3Seam, VectorBase};
use unievent_evt::{AnyDecoder, Decoder, Evt2Decoder, Evt2Span, Evt2State, Evt3Decoder};
use unievent_stream::{EventBatch, Mark, SoaSink};

struct Line<T> {
    next: usize,
    taken: usize,
    stop: bool,
    slots: Vec<Option<Option<T>>>,
}

struct Stop<'a, T>(&'a Mutex<Line<T>>, &'a Condvar);

impl<T> Drop for Stop<'_, T> {
    fn drop(&mut self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
        self.1.notify_all();
    }
}

pub(crate) fn in_order<T: Send>(p: usize, items: usize, make: impl Fn(usize) -> Option<T> + Sync, mut take: impl FnMut(T) -> bool) -> Option<usize> {
    if p < 2 || unievent_parallel::in_worker() {
        return None;
    }
    let pool = unievent_parallel::pool_for(p - 1)?;
    let window = 2 * p;
    let line = Mutex::new(Line { next: 0, taken: 0, stop: false, slots: (0..window).map(|_| None).collect() });
    let (ready, room) = (Condvar::new(), Condvar::new());
    let lock = || line.lock().unwrap_or_else(|e| e.into_inner());
    let work = || loop {
        let i = {
            let mut l = lock();
            while !l.stop && l.next < items && l.next >= l.taken + window {
                l = room.wait(l).unwrap_or_else(|e| e.into_inner());
            }
            if l.stop || l.next >= items {
                return;
            }
            l.next += 1;
            l.next - 1
        };
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(i))).ok().flatten();
        lock().slots[i % window] = Some(made);
        ready.notify_one();
    };
    let mut taken = 0;
    pool.in_place_scope(|scope| {
        for _ in 1..p {
            scope.spawn(|_| work());
        }
        let _stop = Stop(&line, &room);
        while taken < items {
            let made = {
                let mut l = lock();
                loop {
                    if let Some(m) = l.slots[taken % window].take() {
                        break m;
                    }
                    l = ready.wait(l).unwrap_or_else(|e| e.into_inner());
                }
            };
            let Some(t) = made else { break };
            if !take(t) {
                break;
            }
            taken += 1;
            lock().taken = taken;
            room.notify_one();
        }
    });
    Some(taken)
}

pub(crate) struct Spare<T>(Mutex<Vec<Vec<T>>>);

impl<T> Spare<T> {
    pub(crate) fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }
    pub(crate) fn take(&self) -> Vec<T> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default()
    }
    pub(crate) fn give(&self, mut v: Vec<T>) {
        v.clear();
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(v);
    }
}

pub(crate) fn lends_slots<S: Sink>(sink: &mut S) -> bool {
    let lends = sink.cd_slots(0).is_some();
    if lends {
        sink.cd_commit(0);
    }
    lends
}

pub(crate) const SERIAL_CHUNK: usize = 1 << 18;

/// Most participants a decode takes by itself.
const MAX_PARTICIPANTS: usize = 16;
/// A payload under this decodes serially unless participants are set ([`RawReader::with_workers`]).
pub(crate) const SERIAL_BELOW: u64 = 8 << 20;
/// Ranges are cut to this size unless it is set ([`RawReader::with_range_bytes`]): small enough that a range's bytes,
/// read once to scan and once to decode, are still in the core's cache, which matters where memory is the bound (a
/// Raspberry Pi 5 with ranges of tens of MB decoded slower on 4 cores than on 1).
const RANGE: u64 = 64 << 10;

/// Participants for `set` ([`RawReader::with_workers`]): the CPUs this process may run on (its affinity), at most
/// [`MAX_PARTICIPANTS`], when 0.
pub(crate) fn participants(set: usize) -> usize {
    if set > 0 {
        return set.min(64);
    }
    unievent_parallel::threads().min(MAX_PARTICIPANTS)
}

/// `[start, end)` (whole units of `unit` bytes) cut on unit boundaries into ranges of `bytes` when set, else into
/// ranges of [`RANGE`], at least p.
pub(crate) fn cut(start: u64, end: u64, p: usize, bytes: u64, unit: u64) -> Vec<(u64, u64)> {
    let len = end - start;
    let n = if bytes > 0 { len.div_ceil(bytes) } else { (len / RANGE).max(p as u64) }.max(1);
    let step = len.div_ceil(n).next_multiple_of(unit).max(unit);
    (0..).map(|i| start + i * step).take_while(|&a| a < end).map(|a| (a, (a + step).min(end))).collect()
}

pub(crate) fn cut_aligned(start: u64, end: u64, base: u64, r: u64) -> Vec<(u64, u64)> {
    let mut v = Vec::with_capacity(((end - start) / r + 2) as usize);
    let mut a = start;
    while a < end {
        let b = (base + ((a - base) / r + 1) * r).min(end);
        v.push((a, b));
        a = b;
    }
    v
}

/// Consecutive ranges a participant takes at once.
const GROUP: usize = 32;

/// `work` on the calling thread and on `p - 1` more (at most one per group), each taking the next free share of
/// [`GROUP`] consecutive items, or of a quarter of a participant's part when that is fewer, until none is left, so a
/// participant writes contiguous stretches of the rows and one slowed by another process holds back only its own share.
pub(crate) fn on_blocks(p: usize, items: usize, work: impl Fn(Range<usize>) + Sync) {
    let next = AtomicUsize::new(0);
    let participants = p.min(items.div_ceil(GROUP));
    let grain = GROUP.min(items.div_ceil(4 * participants.max(1)));
    // Capture only the caller's test probe; unrelated concurrent reads have none.
    #[cfg(test)]
    let probe = crate::worker_identity_tests::capture();
    let run = || {
        #[cfg(test)]
        crate::worker_identity_tests::task_entry(&probe);
        #[cfg(test)]
        let mut first = true;
        loop {
            let g = next.fetch_add(1, Relaxed) * grain;
            if g >= items {
                break;
            }
            #[cfg(test)]
            if first {
                crate::worker_identity_tests::first_block(&probe);
                first = false;
            }
            work(g..(g + grain).min(items));
        }
    };
    if participants <= 1 || unievent_parallel::in_worker() {
        run();
        return;
    }
    // RAW and DAT count the caller among participants. Each background task drains only this invocation's blocks.
    let Some(pool) = unievent_parallel::pool_for(participants - 1) else {
        run();
        return;
    };
    pool.in_place_scope(|scope| {
        for _ in 1..participants {
            scope.spawn(|_| run());
        }
        run();
    });
}

/// Bytes `[a, b)` of `file` into `buf`; false on any read short of them (a file that shrank).
pub(crate) fn read_range(file: &File, (a, b): (u64, u64), buf: &mut Vec<u8>) -> bool {
    buf.resize((b - a) as usize, 0);
    file.read_exact_at(buf, a).is_ok()
}

/// Phase A: every range's span, `None` when one is not decoded on its own or a read fails.
fn scan(file: &File, d: &Evt2Decoder, ranges: &[(u64, u64)], p: usize) -> Option<Vec<Evt2Span>> {
    let stop = AtomicBool::new(false);
    let out: Vec<Mutex<Option<Evt2Span>>> = ranges.iter().map(|_| Mutex::new(None)).collect();
    #[cfg(test)]
    let _phase = crate::worker_identity_tests::phase(crate::worker_identity_tests::Phase::Evt2Scan);
    on_blocks(p, ranges.len(), |block| {
        let mut buf = Vec::new();
        for (i, &r) in block.clone().zip(&ranges[block]) {
            if stop.load(Relaxed) {
                break;
            }
            let span = read_range(file, r, &mut buf).then(|| d.span(&buf)).filter(|s| !s.serial);
            if span.is_none() {
                stop.store(true, Relaxed);
            }
            *out[i].lock().unwrap_or_else(|e| e.into_inner()) = span;
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
}

/// A range's entry state, the state the chain gives its end, and the wraps its first TIME_HIGH makes.
type Seed = (Evt2State, Evt2State, u64);

/// Phase B: every range decoded from its seed into its rows; `None` unless each wrote exactly its rows and ended in
/// the chain's state with the span's counts.
fn decode_ranges(file: &File, d: &Evt2Decoder, ranges: &[(u64, u64)], spans: &[Evt2Span], seeds: &[Seed], rows: &[Mutex<Option<RowRange<'_>>>], p: usize) -> Option<Vec<(Filled, Evt2Decoder)>> {
    let stop = AtomicBool::new(false);
    let out: Vec<Mutex<Option<(Filled, Evt2Decoder)>>> = ranges.iter().map(|_| Mutex::new(None)).collect();
    #[cfg(test)]
    let _phase = crate::worker_identity_tests::phase(crate::worker_identity_tests::Phase::Evt2Rowfill);
    on_blocks(p, ranges.len(), |block| {
        let mut buf = Vec::new();
        for (i, &r) in block.clone().zip(&ranges[block]) {
            if stop.load(Relaxed) {
                break;
            }
            let row = rows[i].lock().unwrap_or_else(|e| e.into_inner()).take();
            let (Some(row), true) = (row, read_range(file, r, &mut buf)) else {
                stop.store(true, Relaxed);
                break;
            };
            let ((entry, exit, wraps), s) = (seeds[i], &spans[i]);
            let mut f = d.fork(entry);
            let proof = f.fill_rows(&buf, row);
            let c = f.counters();
            let exact = f.state() == Some(exit) && c.time_loops == wraps + s.loops && c.reserved_words == s.reserved && c.out_of_range_words == s.dropped;
            match proof.filter(|_| exact) {
                Some(proof) => *out[i].lock().unwrap_or_else(|e| e.into_inner()) = Some((proof, f)),
                None => stop.store(true, Relaxed),
            }
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
}

const EVT3_RANGE: u64 = 128 << 10;
const LOOK: u64 = 4 << 10;
const MARKS_DENSE: usize = 128;

fn marks_dense(words: &[u8]) -> bool {
    let marks = words.chunks_exact(2).filter(|w| matches!(w[1] >> 4, 0xA | 0xE)).count();
    marks * MARKS_DENSE > words.len() / 2
}

fn places_marks<S: Sink>(sink: &mut S) -> bool {
    sink.places_marks_back() && sink.cd_spare(0).is_some()
}

fn replay<S: Sink>(b: &EventBatch, sink: &mut S) {
    let (x, y, p, t) = (b.x(), b.y(), b.p(), b.t());
    let mut at = 0;
    for m in b.marks() {
        if m.row > at {
            sink.cd_columns(&x[at..m.row], &y[at..m.row], &p[at..m.row], &t[at..m.row]);
            at = m.row;
        }
        match m.mark {
            Mark::Trigger { t, id, value } => sink.trigger(t, id, value),
            Mark::Others { t, subtype, payload } => sink.others(t, subtype, payload),
            Mark::Epoch { t, epoch } => sink.clock_epoch(epoch, t),
        }
    }
    if at < t.len() {
        sink.cd_columns(&x[at..], &y[at..], &p[at..], &t[at..]);
    }
}

fn spread(p: usize, items: usize, work: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    let run = || loop {
        let i = next.fetch_add(1, Relaxed);
        if i >= items {
            break;
        }
        work(i);
    };
    let q = p.min(items);
    if q <= 1 || unievent_parallel::in_worker() {
        run();
        return;
    }
    let Some(pool) = unievent_parallel::pool_for(q - 1) else {
        run();
        return;
    };
    pool.in_place_scope(|scope| {
        for _ in 1..q {
            scope.spawn(|_| run());
        }
        run();
    });
}

fn emit<S: Sink>(sink: &mut S, batches: &[EventBatch], p: usize) {
    let total: usize = batches.iter().map(|b| b.len()).sum();
    let marked = batches.iter().any(|b| !b.marks().is_empty());
    if total == 0 || (marked && !sink.places_marks_back()) {
        for b in batches {
            replay(b, sink);
        }
        return;
    }
    let Some(mut sp) = sink.cd_spare(total).filter(|s| s.room() >= total) else {
        for b in batches {
            replay(b, sink);
        }
        return;
    };
    let mut lent = sp.ranges();
    let rows: Vec<Mutex<Option<RowRange<'_>>>> = batches.iter().map(|b| Mutex::new(lent.take(b.len()))).collect();
    let proofs: Vec<Mutex<Option<Filled>>> = batches.iter().map(|_| Mutex::new(None)).collect();
    spread(p, batches.len(), |k| {
        let r = rows[k].lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(r) = r {
            let b = &batches[k];
            *proofs[k].lock().unwrap_or_else(|e| e.into_inner()) = Some(r.copy_columns(b.x(), b.y(), b.p(), b.t()));
        }
    });
    drop(rows);
    let counted = sp.commit(proofs.into_iter().filter_map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())));
    drop(sp);
    assert_eq!(counted, total, "parallel EVT 3.0: copied rows counted short");
    if marked {
        let mut before = 0;
        for b in batches {
            for m in b.marks() {
                let mark = match m.mark {
                    Mark::Trigger { t, id, value } => RowMark::Trigger { t, id, value },
                    Mark::Others { t, subtype, payload } => RowMark::Others { t, subtype, payload },
                    Mark::Epoch { .. } => unreachable!("a range with a clock epoch stops before its rows are placed"),
                };
                sink.mark_back(total - before - m.row, mark);
            }
            before += b.len();
        }
    }
}

impl<R: Read> RawReader<R> {
    /// The rest of an opened EVT 2.0 file on several threads into `sink`, which then holds every event of the file and
    /// this reader is done; when the conditions do not hold (see the module) or a range does not decode on its own,
    /// at most the serial head is decoded, and the caller decodes the rest serially.
    pub(crate) fn decode_parallel<S: Sink>(&mut self, sink: &mut S) -> Result<(), RawError> {
        self.parallel = 0;
        let p = participants(self.workers);
        let Some(payload) = self.payload_len else { return Ok(()) };
        if self.file.is_none() || p < 2 || self.payload_read != 0 || !sink.coalesces_flushes() || !matches!(self.decoder, AnyDecoder::Evt2(_)) || (self.workers == 0 && payload < SERIAL_BELOW) {
            return Ok(());
        }
        while !matches!(&self.decoder, AnyDecoder::Evt2(d) if d.state().is_some()) {
            if !self.next_chunk(sink)? {
                return Ok(());
            }
        }
        // the ranges start at the word the head's carried bytes begin; those bytes are given back on success
        let start = self.header.header_bytes + self.payload_read - self.decoder.pending_bytes() as u64;
        let end = self.header.header_bytes + payload;
        let (Some(file), AnyDecoder::Evt2(d)) = (&self.file, &self.decoder) else { return Ok(()) };
        if start >= end || file.metadata()?.len() != end {
            return Ok(());
        }
        let words_end = start + ((end - start) & !3);
        let ranges = cut(start, words_end, p, self.range_bytes as u64, 4);
        if self.range_bytes == 0 && p.min(ranges.len().div_ceil(GROUP)) < 2 {
            return Ok(());
        }
        let Some(spans) = scan(file, d, &ranges, p) else { return Ok(()) };
        let (mut state, mut seeds, mut total) = (d.state().expect("the head set the base"), Vec::with_capacity(spans.len()), 0u64);
        for s in &spans {
            let Some((exit, wraps)) = d.after(state, s) else { return Ok(()) };
            seeds.push((state, exit, wraps));
            (state, total) = (exit, total + s.kept);
        }
        let Ok(total) = usize::try_from(total) else { return Ok(()) };
        let Some(mut sp) = sink.cd_spare(total) else { return Ok(()) };
        if sp.room() < total {
            return Ok(());
        }
        let mut lent = sp.ranges();
        let rows: Vec<Mutex<Option<RowRange<'_>>>> = spans.iter().map(|s| Mutex::new(lent.take(s.kept as usize))).collect();
        let Some(done) = decode_ranges(file, d, &ranges, &spans, &seeds, &rows, p) else { return Ok(()) };
        drop(rows);
        let (proofs, forks): (Vec<Filled>, Vec<Evt2Decoder>) = done.into_iter().unzip();
        let mut tail = [0u8; 3];
        let t = (end - words_end) as usize;
        if file.read_exact_at(&mut tail[..t], words_end).is_err() {
            return Ok(());
        }
        let counted = sp.commit(proofs);
        drop(sp);
        assert_eq!(counted, total, "parallel EVT 2.0: proofs of consecutive ranges counted short");
        let AnyDecoder::Evt2(d) = &mut self.decoder else { unreachable!("checked above") };
        d.unread_carry();
        for f in &forks {
            d.absorb(f);
        }
        self.payload_read = payload;
        self.decoder.decode(&tail[..t], sink);
        self.parallel = ranges.len();
        self.decoder.finish(sink);
        self.take_holes();
        self.done = true;
        Ok(())
    }

    pub(crate) fn decode_records_parallel<S: Sink>(&mut self, sink: &mut S) -> Result<(), RawError> {
        let p = participants(self.workers);
        let Some(payload) = self.payload_len else { return Ok(()) };
        if self.done || self.file.is_none() || p < 2 || self.payload_read != 0 || !matches!(self.decoder, AnyDecoder::Evt2(_)) || (self.workers == 0 && payload < SERIAL_BELOW) || !lends_slots(sink) {
            return Ok(());
        }
        while !matches!(&self.decoder, AnyDecoder::Evt2(e) if e.state().is_some()) {
            if !self.next_chunk(sink)? {
                return Ok(());
            }
        }
        let start = self.header.header_bytes + self.payload_read - (self.decoder.pending_bytes() as u64);
        let end = self.header.header_bytes + payload;
        let (Some(file), AnyDecoder::Evt2(d)) = (&self.file, &mut self.decoder) else { return Ok(()) };
        if start >= end || file.metadata()?.len() != end {
            return Ok(());
        }
        let words_end = start + ((end - start) & !3);
        let ranges = cut(start, words_end, p, self.range_bytes as u64, 4);
        if self.range_bytes == 0 && ranges.len().div_ceil(GROUP).min(p) < 2 {
            return Ok(());
        }
        let Some(spans) = scan(file, d, &ranges, p) else { return Ok(()) };
        let (mut state, mut seeds) = (d.state().expect("the head set the base"), Vec::with_capacity(spans.len()));
        for s in &spans {
            let Some((exit, wraps)) = d.after(state, s) else { return Ok(()) };
            seeds.push((std::mem::replace(&mut state, exit), exit, wraps));
        }
        let tpl = d.clone();
        let _ = d.unread_carry();
        let (bufs, outs) = (Spare::<u8>::new(), Spare::<EventCD>::new());
        let make = |i: usize| {
            let mut buf = bufs.take();
            let read = read_range(file, ranges[i], &mut buf);
            let ((entry, exit, wraps), s) = (seeds[i], &spans[i]);
            let mut f = tpl.fork(entry);
            let mut recs = outs.take();
            recs.reserve(s.kept as usize);
            let mut out = AosBatch::new(|ev: &[EventCD]| recs.extend_from_slice(ev));
            if read {
                f.decode(&buf, &mut out);
            }
            out.flush();
            drop(out);
            bufs.give(buf);
            let c = f.counters();
            let exact = read && f.state() == Some(exit) && f.pending_bytes() == 0 && recs.len() as u64 == s.kept && c.time_loops == wraps + s.loops && c.reserved_words == s.reserved && c.out_of_range_words == s.dropped;
            exact.then_some((recs, f))
        };
        let taken = in_order(p, ranges.len(), make, |(recs, f): (Vec<EventCD>, Evt2Decoder)| {
            sink.cd_records(&recs);
            sink.flush();
            d.absorb(&f);
            outs.give(recs);
            true
        })
        .unwrap_or(0);
        let mut at = if taken == ranges.len() { words_end } else { ranges[taken].0 };
        let mut chunk = vec![0u8; SERIAL_CHUNK];
        loop {
            let n = file.read_at(&mut chunk, at)?;
            if n == 0 {
                break;
            }
            at += n as u64;
            self.decoder.decode(&chunk[..n], sink);
        }
        self.payload_read = at - self.header.header_bytes;
        self.parallel = taken;
        self.decoder.finish(sink);
        self.take_holes();
        self.done = true;
        Ok(())
    }

    pub(crate) fn decode_evt3_parallel<S: Sink>(&mut self, sink: &mut S) -> Result<(), RawError> {
        let p = participants(self.workers);
        let Some(payload) = self.payload_len else { return Ok(()) };
        if self.done || self.file.is_none() || p < 2 || self.payload_read != 0 || !matches!(self.decoder, AnyDecoder::Evt3(_)) || (self.workers == 0 && payload < SERIAL_BELOW) || !sink.coalesces_flushes() || lends_slots(sink) {
            return Ok(());
        }
        while !matches!(&self.decoder, AnyDecoder::Evt3(e) if e.high_loops().is_some()) {
            if !self.next_chunk(sink)? {
                return Ok(());
            }
        }
        let geometry = self.geometry();
        let held = self.decoder.pending_bytes() as u64;
        let (start, end) = (self.header.header_bytes + self.payload_read - held, self.header.header_bytes + payload);
        let (Some(file), AnyDecoder::Evt3(d)) = (&self.file, &mut self.decoder) else { return Ok(()) };
        if start >= end || file.metadata()?.len() != end {
            return Ok(());
        }
        let words_end = start + ((end - start) & !1);
        let header = self.header.header_bytes;
        let ranges = if self.range_bytes > 0 { cut(start, words_end, p, self.range_bytes as u64, 2) } else { cut_aligned(start, words_end, header, EVT3_RANGE) };
        if ranges.len() < 2 || (self.range_bytes == 0 && ranges.len() < 2 * p) {
            return Ok(());
        }
        let mut probe = Vec::new();
        if !read_range(file, ranges[0], &mut probe) || (marks_dense(&probe) && !places_marks(sink)) {
            return Ok(());
        }
        let looks: Vec<u64> = ranges.iter().map(|&(a, b)| b - (b - a).min(LOOK)).collect();
        let stop = AtomicBool::new(false);
        let highs: Vec<Mutex<Option<(Evt3Highs, Evt3Highs)>>> = ranges.iter().map(|_| Mutex::new(None)).collect();
        on_blocks(p, ranges.len(), |block| {
            let mut buf = Vec::new();
            for (i, &r) in block.clone().zip(&ranges[block]) {
                if stop.load(Relaxed) {
                    break;
                }
                let split = (looks[i] - r.0) as usize;
                let h = read_range(file, r, &mut buf)
                    .then(|| (Evt3Decoder::highs_through_marks(&buf[..split]), Evt3Decoder::highs_through_marks(&buf[split..])))
                    .filter(|(a, b)| !a.serial && !b.serial);
                if h.is_none() {
                    stop.store(true, Relaxed);
                }
                *highs[i].lock().unwrap_or_else(|e| e.into_inner()) = h;
            }
        });
        let mut at = d.high_loops().expect("the head set the base");
        let mut entries = Vec::with_capacity(ranges.len());
        for h in highs {
            let Some((a, b)) = h.into_inner().unwrap_or_else(|e| e.into_inner()) else { return Ok(()) };
            let Some(mid) = Evt3Decoder::after_highs(at, &a) else { return Ok(()) };
            let Some(next) = Evt3Decoder::after_highs(mid, &b) else { return Ok(()) };
            entries.push(mid);
            at = next;
        }
        let _ = d.unread_carry();
        let tpl = d.clone();
        let bufs = Spare::<u8>::new();
        let decode = |i: usize, b: &mut EventBatch| {
            let mut buf = bufs.take();
            let from = if i == 0 { ranges[0].0 } else { looks[i - 1] };
            let read = read_range(file, (from, ranges[i].1), &mut buf);
            let out = read.then(|| {
                let mut f = if i == 0 { tpl.clone() } else { tpl.fork_at(entries[i - 1]) };
                let split = (ranges[i].0 - from) as usize;
                if i > 0 {
                    f.decode(&buf[..split], &mut Each(|_: u16, _: u16, _: u8, _: i64| {}));
                }
                let guess = (i > 0).then(|| f.seam());
                f.restart_counters();
                f.decode(&buf[split..], &mut SoaSink::new(b));
                let used = guess.map_or(VectorBase::Read, |g| g.vector_base_use(&buf[split..]));
                (guess, f, used)
            });
            bufs.give(buf);
            out
        };
        let epoch = |b: &EventBatch| b.marks().iter().any(|m| matches!(m.mark, Mark::Epoch { .. }));
        let window = 4 * p;
        let mut spare: Vec<EventBatch> = (0..window).map(|_| EventBatch::new(geometry)).collect();
        let mut buf = Vec::new();
        let (mut taken, mut redone, mut stopped) = (0usize, 0usize, false);
        while taken < ranges.len() && !stopped {
            let n = window.min(ranges.len() - taken);
            let slots: Vec<Mutex<(EventBatch, Option<(Option<Evt3Seam>, Evt3Decoder, VectorBase)>)>> = spare.drain(..n).map(|b| Mutex::new((b, None))).collect();
            spread(p, n, |k| {
                let mut s = slots[k].lock().unwrap_or_else(|e| e.into_inner());
                let (b, out) = &mut *s;
                *out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode(taken + k, b))).ok().flatten();
            });
            let mut good = Vec::with_capacity(n);
            for (k, s) in slots.into_iter().enumerate() {
                let (mut b, out) = s.into_inner().unwrap_or_else(|e| e.into_inner());
                if !stopped {
                    match out {
                        Some((guess, f, used)) if !epoch(&b) && guess.map_or(true, |g| g == d.seam() || (used != VectorBase::Read && g.equal_but_vector_base(&d.seam()))) => {
                            let entry = d.seam();
                            d.absorb(&f);
                            if used == VectorBase::Untouched {
                                d.keep_vector_base(&entry);
                            }
                            self.grid.mark(d, ranges[taken + k].1 - header);
                            good.push(b);
                            continue;
                        }
                        Some(_) if !epoch(&b) => {
                            b.reset(geometry);
                            let mut g = d.clone();
                            g.restart_counters();
                            if read_range(file, ranges[taken + k], &mut buf) {
                                g.decode(&buf, &mut SoaSink::new(&mut b));
                                if !epoch(&b) {
                                    d.absorb(&g);
                                    self.grid.mark(d, ranges[taken + k].1 - header);
                                    redone += 1;
                                    good.push(b);
                                    continue;
                                }
                            }
                            stopped = true;
                        }
                        _ => stopped = true,
                    }
                }
                b.reset(geometry);
                spare.push(b);
            }
            emit(sink, &good, p);
            sink.flush();
            taken += good.len();
            for mut b in good {
                b.reset(geometry);
                spare.push(b);
            }
        }
        let mut at = if taken == ranges.len() { words_end } else { ranges[taken].0 };
        let mut chunk = vec![0u8; SERIAL_CHUNK];
        loop {
            let n = self.file.as_ref().map_or(Ok(0), |f| f.read_at(&mut chunk, at))?;
            if n == 0 {
                break;
            }
            self.feed(&chunk[..n], at - header, sink);
            at += n as u64;
        }
        self.payload_read = at - header;
        self.parallel = taken - redone;
        self.finish_decoder(sink);
        self.take_holes();
        self.done = true;
        Ok(())
    }

    pub(crate) fn decode_evt3_records_parallel<S: Sink>(&mut self, sink: &mut S) -> Result<(), RawError> {
        let p = participants(self.workers);
        let Some(payload) = self.payload_len else { return Ok(()) };
        if self.done || self.file.is_none() || p < 2 || self.payload_read != 0 || !matches!(self.decoder, AnyDecoder::Evt3(_)) || (self.workers == 0 && payload < SERIAL_BELOW) || !lends_slots(sink) {
            return Ok(());
        }
        while !matches!(&self.decoder, AnyDecoder::Evt3(e) if e.high_loops().is_some()) {
            if !self.next_chunk(sink)? {
                return Ok(());
            }
        }
        let held = self.decoder.pending_bytes() as u64;
        let (start, end) = (self.header.header_bytes + self.payload_read - held, self.header.header_bytes + payload);
        let (Some(file), AnyDecoder::Evt3(d)) = (&self.file, &mut self.decoder) else { return Ok(()) };
        if start >= end || file.metadata()?.len() != end {
            return Ok(());
        }
        let words_end = start + ((end - start) & !1);
        let header = self.header.header_bytes;
        let ranges = if self.range_bytes == 0 && (words_end - start) / RANGE >= p as u64 { cut_aligned(start, words_end, header, RANGE) } else { cut(start, words_end, p, self.range_bytes as u64, 2) };
        if self.range_bytes == 0 && ranges.len().div_ceil(GROUP).min(p) < 2 {
            return Ok(());
        }
        let stop = AtomicBool::new(false);
        let highs: Vec<Mutex<Option<Evt3Highs>>> = ranges.iter().map(|_| Mutex::new(None)).collect();
        on_blocks(p, ranges.len(), |block| {
            let mut buf = Vec::new();
            for (i, &r) in block.clone().zip(&ranges[block]) {
                if stop.load(Relaxed) {
                    break;
                }
                let h = read_range(file, r, &mut buf).then(|| Evt3Decoder::highs(&buf)).filter(|h| !h.serial);
                if h.is_none() {
                    stop.store(true, Relaxed);
                }
                *highs[i].lock().unwrap_or_else(|e| e.into_inner()) = h;
            }
        });
        let mut at = d.high_loops().expect("the head set the base");
        let mut entries = Vec::with_capacity(ranges.len());
        for h in highs {
            let Some(h) = h.into_inner().unwrap_or_else(|e| e.into_inner()) else { return Ok(()) };
            entries.push(at);
            let Some(next) = Evt3Decoder::after_highs(at, &h) else { return Ok(()) };
            at = next;
        }
        let _ = d.unread_carry();
        let tpl = d.clone();
        let (bufs, outs) = (Spare::<u8>::new(), Spare::<EventCD>::new());
        let make = |i: usize| {
            let mut buf = bufs.take();
            let from = if i == 0 { ranges[0].0 } else { ranges[i - 1].0 };
            let read = read_range(file, (from, ranges[i].1), &mut buf);
            let mut f = if i == 0 { tpl.clone() } else { tpl.fork_at(entries[i - 1]) };
            let split = (ranges[i].0 - from) as usize;
            if read && i > 0 {
                f.decode(&buf[..split], &mut Each(|_: u16, _: u16, _: u8, _: i64| {}));
            }
            let guess = (i > 0).then(|| f.seam());
            f.restart_counters();
            let mut recs = outs.take();
            let mut out = AosBatch::new(|ev: &[EventCD]| recs.extend_from_slice(ev));
            if read {
                f.decode(&buf[split..], &mut out);
            }
            out.flush();
            drop(out);
            bufs.give(buf);
            read.then_some((i, guess, recs, f))
        };
        let mut redone = 0usize;
        let mut buf = Vec::new();
        let grid = &mut self.grid;
        let taken = in_order(p, ranges.len(), make, |(i, guess, recs, f): (usize, Option<Evt3Seam>, Vec<EventCD>, Evt3Decoder)| {
            if guess.map_or(true, |g| g == d.seam()) {
                sink.cd_records(&recs);
                sink.flush();
                d.absorb(&f);
                grid.mark(d, ranges[i].1 - header);
                outs.give(recs);
                return true;
            }
            outs.give(recs);
            if !read_range(file, ranges[i], &mut buf) {
                return false;
            }
            let mut g = d.clone();
            g.restart_counters();
            g.decode(&buf, sink);
            d.absorb(&g);
            grid.mark(d, ranges[i].1 - header);
            redone += 1;
            true
        })
        .unwrap_or(0);
        let mut at = if taken == ranges.len() { words_end } else { ranges[taken].0 };
        let mut chunk = vec![0u8; SERIAL_CHUNK];
        loop {
            let n = self.file.as_ref().map_or(Ok(0), |f| f.read_at(&mut chunk, at))?;
            if n == 0 {
                break;
            }
            self.feed(&chunk[..n], at - header, sink);
            at += n as u64;
        }
        self.payload_read = at - header;
        self.parallel = taken - redone;
        self.finish_decoder(sink);
        self.take_holes();
        self.done = true;
        Ok(())
    }
}

#[cfg(test)]
mod grain_tests {
    use super::*;

    fn claims(p: usize, items: usize) -> Vec<Range<usize>> {
        let got = Mutex::new(Vec::new());
        on_blocks(p, items, |r| got.lock().unwrap().push(r));
        let mut got = got.into_inner().unwrap();
        got.sort_by_key(|r| r.start);
        got
    }

    #[test]
    fn today_a_small_job_is_claimed_in_shares_another_participant_can_take_over() {
        let small = claims(2, 64);
        assert_eq!(small.iter().map(|r| r.len()).sum::<usize>(), 64);
        assert!(small.windows(2).all(|w| w[0].end == w[1].start));
        assert!(small.iter().all(|r| r.len() <= 8), "SMALL_JOBS_MUST_CLAIM_SMALL_SHARES: {small:?}");
        let large = claims(4, 4096);
        assert_eq!(large.iter().map(|r| r.len()).sum::<usize>(), 4096);
        assert!(large.iter().all(|r| r.len() == GROUP), "LARGE_JOBS_MUST_KEEP_WHOLE_GROUPS: {:?}", &large[..4]);
    }
}
