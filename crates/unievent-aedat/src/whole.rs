//! Whole-stream decode on several threads. The coordinator owns publication and observable accounting in
//! table order. Workers read uncached opened-file packet bodies, decompress packets and, into a sink that lends rows, write each packet's
//! events straight into its final rows: the rows the table's element counts place it at.
use super::*;
use std::cell::Cell;
use std::collections::VecDeque;

#[derive(Default)]
struct Job<'s> { raw: Input, body: Vec<u8>, packet: Option<PacketRef>, error: Option<String>, positioned: bool, rows: Option<RowRange<'s>>, recs: Vec<EventCD> }

/// A worker's result for one packet: where its events lie in its body, or its error; when they were written into its
/// rows, the proof with the out-of-geometry and non-binary-polarity counts; the LZ4 matches with offset 0 its body held.
struct Done { result: Result<(usize, usize), String>, written: Option<(Filled, (u64, u64))>, zeros: u64, times: TimeSummary }

/// A packet decoded after the rows stopped, its body kept for the coordinator to deliver, with its LZ4 matches with
/// offset 0.
type Held = (PacketRef, Result<(usize, usize), String>, Input, u64);

/// Rows a sink is asked to lend at once (16 Mi events, 240 MiB of columns).
const ROWS_AT_ONCE: usize = 1 << 24;

impl<R: Read + Seek> Aedat4Reader<R> {
    /// Threads a traversal of `stream` uses. Explicit counts retain the 16-packet and 1-MiB gates.
    /// The default uses the same byte grain, with conservative work estimates for NONE and ZSTD;
    /// unknown or implausible table metadata retains the byte policy. See [`Self::with_workers`].
    pub fn workers_for(&self, stream: &StreamInfo) -> usize {
        let (n, bytes) = self.packets.iter().filter(|p| p.stream == stream.id).fold((0usize, 0u64), |(n, b), p| (n + 1, b + p.size as u64));
        if n < 16 { return 1; }
        if self.workers > 0 {
            return if bytes < 1 << 20 { 1 } else { self.workers.min(parallel::MAX_WORKERS) };
        }
        let work = if matches!(self.compression, Compression::None | Compression::Zstd) { self.default_work(stream) } else { None };
        if self.compression == Compression::None && work.is_some_and(|(_, upper)| upper <= 524_288) {
            return 1;
        }
        let promote_zstd = self.compression == Compression::Zstd && work.is_some_and(|(events, _)| events >= 131_072);
        if bytes < 1 << 20 && !promote_zstd { return 1; }
        let available = parallel::available();
        let byte_workers = if bytes < 1 << 20 { 1 } else { available.min((bytes >> 20) as usize) };
        if promote_zstd {
            return byte_workers.max(available.min(4));
        }
        byte_workers
    }

    /// A bounded work estimate from every selected table entry, not validation of its payload.
    /// NONE's stored-byte upper bound does not trust an understated element count. A compressed
    /// count is usable only within the existing row-count bound; decode still checks actual counts.
    fn default_work(&self, stream: &StreamInfo) -> Option<(u64, u64)> {
        let (mut events, mut upper) = (0u64, 0u64);
        for p in self.packets.iter().filter(|p| p.stream == stream.id) {
            if p.size as u64 > MAX_PACKET || p.offset.checked_add(p.size as u64)? > self.file_size { return None; }
            events = events.checked_add(self.table_rows(p)? as u64)?;
            upper = upper.checked_add(p.size as u64 / 16)?;
        }
        Some((events, upper))
    }

    /// [`Aedat4Reader::decode_stream`] on `workers` threads (one: the calling thread alone): the same events in the
    /// same order, the same counters and ledger, the same flushes in table order, each right after its packet's
    /// events. Packets run on the calling thread until the first event is delivered (its clock epoch comes first).
    /// Into a sink that lends rows ([`Sink::cd_spare`]) and coalesces flushes ([`Sink::coalesces_flushes`]), the
    /// workers then write each packet whose events are its table count, none with a negative coordinate, into its
    /// rows, and its flush follows once all those rows are the sink's; another packet (a count that is off or
    /// missing, a negative coordinate, a packet that fails) is delivered by the calling thread, and the rows start
    /// again after it. Into any other sink the workers decompress and the calling thread delivers each packet.
    pub fn decode_stream_parallel<S: Sink>(&mut self, stream: &StreamInfo, sink: &mut S, workers: usize) -> Result<(), AedatError> {
        let workers = workers.clamp(1, parallel::MAX_WORKERS);
        if workers == 1 && !(sink.slots_first() && sink.coalesces_flushes() && !sink.cd_slots_keep_tail() && self.packet_file.is_some()) {
            return self.decode_stream_serial(stream, sink);
        }
        let traversal = self.begin_stream(stream);
        sink.reserve_events(self.event_bound(stream));
        let mut k = 0;
        while k < self.packets.len() && !self.announced {
            self.packet(k, stream, &traversal, sink);
            k += 1;
        }
        let (triggers, count_triggers) = &traversal;
        if !triggers.is_empty() {
            // Trigger packets are counted, never delivered: the coordinator reads them before the event packets.
            let trig: Vec<(usize, PacketRef)> = self.packets[k..].iter().copied().enumerate()
                .filter(|(_, p)| triggers.contains(&p.stream)).map(|(i, p)| (k + i, p)).collect();
            for (i, (index, p)) in trig.iter().enumerate() {
                self.observe_trigger(*index, reach(p, trig[i + 1..].iter().map(|(_, p)| p), |_| true), *count_triggers);
            }
        }
        // A witnessed reset is rare. Retain its boundary on the coordinator in table order; ordinary and empty
        // trigger streams retain the worker pipeline. The prefix above already delivered through the first event.
        if self.has_time_resets(stream) {
            let traversal = (triggers.clone(), false);
            for index in k..self.packets.len() { self.packet(index, stream, &traversal, sink); }
            return Ok(());
        }
        let mut rest: VecDeque<PacketRef> = self.packets[k..].iter().copied().filter(|p| p.stream == stream.id && !triggers.contains(&p.stream)).collect();
        let (w, h) = stream.size.map_or((u32::MAX, u32::MAX), |g| (g.width as u32, g.height as u32));
        while !rest.is_empty() {
            // a run of packets without a usable table count: decompressed on the workers, delivered here
            let run = rest.iter().take_while(|p| self.table_rows(p).is_none()).count();
            if run > 0 {
                let tail = rest.split_off(run);
                self.direct_phase(std::mem::replace(&mut rest, tail), sink, workers, (w, h));
                continue;
            }
            // rows for the leading packets with table counts, at most ROWS_AT_ONCE: the table's counts are reserved
            // only as far as the packets before have borne them out
            let slots_path = sink.slots_first() && sink.coalesces_flushes() && !sink.cd_slots_keep_tail() && self.packet_file.is_some();
            let cap = if slots_path { usize::MAX } else { ROWS_AT_ONCE };
            let mut lend = 0usize;
            for p in &rest {
                match self.table_rows(p) {
                    Some(n) if lend.checked_add(n).is_some_and(|s| s <= cap) => lend += n,
                    _ => break,
                }
            }
            if slots_path {
                let phase = match sink.cd_slots(lend) {
                    Some(slots) if lend > 0 && slots.len() == lend => Some(self.slots_phase(&mut rest, slots, workers, (w, h))),
                    _ => None,
                };
                let Some((packets, rows, held)) = phase else {
                    self.direct_phase(std::mem::take(&mut rest), sink, workers, (w, h));
                    break;
                };
                sink.cd_commit(rows);
                for _ in 0..packets { sink.flush(); }
                for (p, result, body, zeros) in held {
                    self.counters.lz4_zero_offsets += zeros;
                    let b = self.counters;
                    deliver(&mut self.counters, &mut self.last_time, self.check_time, &mut self.announced, &p, result, &body, (w, h), sink);
                    crate::mark(&mut self.counters, &b, &p);
                }
                if packets == 0 {
                    let tail = rest.split_off(rest.len().min(4 * workers));
                    self.direct_phase(std::mem::replace(&mut rest, tail), sink, workers, (w, h));
                }
                continue;
            }
            // rows only from a sink whose flushes cannot be told apart: another one gets each packet's flush right
            // after its events
            let loan = if sink.coalesces_flushes() { sink.cd_spare(lend) } else { None };
            let Some(mut sp) = loan.filter(|sp| sp.room() >= lend) else {
                // the sink lends no rows, or tells its flushes apart
                self.direct_phase(std::mem::take(&mut rest), sink, workers, (w, h));
                break;
            };
            let (proofs, rows, held) = self.rows_phase(&mut rest, &mut sp, workers, (w, h));
            let packets = proofs.len();
            assert_eq!(sp.commit(proofs), rows, "AEDAT4 rows written out of order");
            drop(sp);
            for _ in 0..packets { sink.flush(); }
            // after a packet that did not fill its rows they start again behind the packets held; when no packet of
            // the round filled its rows, the next few packets are delivered here first
            let stalled = packets == 0;
            for (p, result, body, zeros) in held {
                self.counters.lz4_zero_offsets += zeros;
                let b = self.counters;
                deliver(&mut self.counters, &mut self.last_time, self.check_time, &mut self.announced, &p, result, &body, (w, h), sink);
                crate::mark(&mut self.counters, &b, &p);
            }
            if stalled {
                let tail = rest.split_off(rest.len().min(4 * workers));
                self.direct_phase(std::mem::replace(&mut rest, tail), sink, workers, (w, h));
            }
        }
        self.raw.reclaim();
        Ok(())
    }

    /// A worker owns a whole input window, or borrows a packet range in an immutable shared window.
    fn read_into(&mut self, p: &PacketRef, reach: u64, out: &mut Input, spare: &mut Option<Vec<u8>>) -> Result<(), String> {
        std::mem::take(out).recycle(spare);
        self.read_raw_using(p, reach, spare)?;
        if self.stored == (0, self.raw.len()) {
            // Preserve the original whole-window transfer and logical cache invalidation.
            *out = std::mem::replace(&mut self.raw, Input::cleared(spare));
        } else {
            *out = self.raw.lend(self.stored.0..self.stored.1);
        }
        Ok(())
    }

    /// The rows the table places `p`'s events in: its element count, when known, within what its stored bytes hold
    /// ([`Self::event_bound`]) and at most [`ROWS_AT_ONCE`].
    fn table_rows(&self, p: &PacketRef) -> Option<usize> {
        let held = if self.compression == Compression::None { p.size as u64 / 16 } else { p.size as u64 };
        p.elements.and_then(|e| u64::try_from(e).ok()).filter(|&e| e <= held.min(ROWS_AT_ONCE as u64)).map(|e| e as usize)
    }

    /// Packets from the front of `rest` into consecutive ranges of `sp`, on the workers, until one has no table count
    /// or does not fill its range. Returns the proofs of the packets written, in order, with their rows, and the
    /// packets decoded after the first that was not, that one included.
    fn rows_phase(&mut self, rest: &mut VecDeque<PacketRef>, sp: &mut CdSpare<'_>, workers: usize, (w, h): (u32, u32)) -> (Vec<Filled>, usize, Vec<Held>) {
        let none = self.compression == Compression::None;
        let compression = self.compression;
        let packet_file = self.packet_file.clone();
        // Windows seek_read updates the cursor shared with self.r, including after a worker panic.
        // Drop its hint before any such read. Tests exercise the same policy with that side effect.
        #[cfg(any(windows, test))]
        if packet_file.is_some() { self.io_position = None; }
        let file_size = self.file_size;
        let mut ranges = sp.ranges();
        let (mut proofs, mut rows, mut held) = (Vec::new(), 0usize, Vec::new());
        let stopped = Cell::new(false);
        let mut input_spare = None;
        // Moved out so producer I/O and the ordered consumer have disjoint mutable borrows.
        let mut counters = self.counters;
        let mut last_time = self.last_time;
        let check_time = self.check_time;
        #[cfg(test)] let trace = crate::persistent_tests::trace("rows");
        #[cfg(test)] let temporal_trace = crate::temporal_tests::active();
        parallel::ordered(workers,
            |job: &mut Job| {
                let Some(p) = rest.front().copied() else { return false };
                let Some(n) = (!stopped.get()).then(|| self.table_rows(&p)).flatten() else { return false };
                let Some(range) = ranges.take(n) else { return false };
                rest.pop_front();
                job.packet = Some(p);
                job.rows = Some(range);
                job.positioned = packet_file.is_some() && self.held(&p).is_none();
                job.error = if job.positioned { None } else {
                    self.read_into(&p, reach(&p, rest.iter(), |_| true), &mut job.raw, &mut input_spare).err()
                };
                true
            }, || {
                #[cfg(test)] if let Some(trace) = &trace { trace.enter(); }
                codec::Codecs::default()
            },
            |codec, job| {
                if job.positioned {
                    job.error = read_positioned(packet_file.as_ref().unwrap(), file_size, &job.packet.unwrap(), &mut job.raw).err();
                }
                let (result, zeros) = match &job.error {
                    Some(e) => (Err(e.clone()), 0),
                    None if none => (events_vector(&job.raw), 0),
                    None => {
                        let r = codec.expand(compression, &job.raw, &mut job.body, MAX_PACKET);
                        (r.and_then(|()| events_vector(&job.body)), codec.zero_offsets())
                    }
                };
                let mut times = TimeSummary {
                    #[cfg(test)] trace: temporal_trace.clone(),
                    ..TimeSummary::default()
                };
                let written = match (&result, job.rows.take()) {
                    (Ok((start, n)), Some(range)) => records_rows(&(if none { &job.raw[..] } else { &job.body[..] })[*start..*start + 16 * n], (w, h), range, check_time, &mut times),
                    _ => None,
                };
                Done { result, written, zeros, times }
            },
            |job, done| {
                let p = job.packet.unwrap();
                match (done.written, &done.result) {
                    (Some((proof, (geometry, polarity))), Ok((_start, n))) if !stopped.get() => {
                        let b = counters;
                        if check_time { done.times.apply(&mut counters, &mut last_time); }
                        counters.lz4_zero_offsets += done.zeros;
                        counters.packets += 1;
                        counters.events += *n as u64;
                        counters.out_of_geometry += geometry;
                        counters.polarity_not_binary += polarity;
                        crate::mark(&mut counters, &b, &p);
                        proofs.push(proof);
                        rows += n;
                    }
                    _ => {
                        stopped.set(true);
                        held.push((p, done.result, if none { std::mem::take(&mut job.raw) } else { std::mem::take(&mut job.body).into() }, done.zeros));
                    }
                }
            });
        self.counters = counters;
        self.last_time = last_time;
        (proofs, rows, held)
    }

    fn slots_phase(&mut self, rest: &mut VecDeque<PacketRef>, slots: &mut [EventCD], workers: usize, (w, h): (u32, u32)) -> (usize, usize, Vec<Held>) {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        use std::sync::Mutex;
        let Some(file) = self.packet_file.clone() else { return (0, 0, Vec::new()) };
        #[cfg(any(windows, test))]
        { self.io_position = None; }
        let (none, compression, file_size, check_time) = (self.compression == Compression::None, self.compression, self.file_size, self.check_time);
        let kk = flag_bias((w, h));
        #[cfg(all(feature = "native-lz4", target_os = "linux", target_arch = "x86_64"))]
        if matches!(compression, Compression::Lz4 | Compression::Lz4High) && unievent_lz4::aedat_fast_available() {
            if let Some(done) = self.slots_fast(rest, slots, workers, (w, h), &file) { return done; }
        }
        let mut free = slots;
        let mut parts: Vec<PacketRef> = Vec::new();
        let mut cells: Vec<Mutex<Option<&mut [EventCD]>>> = Vec::new();
        for p in rest.iter() {
            let Some(n) = self.table_rows(p) else { break };
            if n > free.len() { break; }
            let (mine, tail) = std::mem::take(&mut free).split_at_mut(n);
            free = tail;
            parts.push(*p);
            cells.push(Mutex::new(Some(mine)));
        }
        let results: Vec<Mutex<Option<Slotted>>> = (0..parts.len()).map(|_| Mutex::new(None)).collect();
        let (next, bad) = (AtomicUsize::new(0), AtomicUsize::new(usize::MAX));
        let window = (self.raw_at, &self.raw[..]);
        let work = || {
            let (mut codec, mut raw, mut inflated) = (codec::Codecs::default(), Input::default(), Vec::new());
            #[cfg(feature = "native-lz4")]
            if matches!(compression, Compression::Lz4 | Compression::Lz4High) {
                let mut raws: Vec<Input> = (0..SLOT_BATCH).map(|_| Input::default()).collect();
                let mut bodies: Vec<Vec<u8>> = (0..SLOT_BATCH).map(|_| Vec::new()).collect();
                loop {
                    let i = next.fetch_add(SLOT_BATCH, Relaxed);
                    if i >= parts.len() || i > bad.load(Relaxed) { break; }
                    let e = (i + SLOT_BATCH).min(parts.len());
                    let mines: Vec<&mut [EventCD]> = (i..e).map(|k| cells[k].lock().unwrap().take().unwrap()).collect();
                    let got = slot_batch(&parts[i..e], mines, window, (&file, file_size), (none, compression, check_time, kk, (w, h)), (&mut codec, &mut raws, &mut bodies));
                    for (k, g) in (i..e).zip(got) {
                        if g.is_none() { bad.fetch_min(k, Relaxed); }
                        *results[k].lock().unwrap() = g;
                    }
                }
                return;
            }
            loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= parts.len() || i > bad.load(Relaxed) { break; }
                let mine = cells[i].lock().unwrap().take().unwrap();
                let got = slot_packet(&parts[i], mine, window, (&file, file_size), (none, compression, check_time, kk, (w, h)), (&mut codec, &mut raw, &mut inflated));
                if got.is_none() { bad.fetch_min(i, Relaxed); }
                *results[i].lock().unwrap() = got;
            }
        };
        match (workers > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(workers)).flatten() {
            Some(pool) => pool.in_place_scope(|scope| { for _ in 0..workers { scope.spawn(|_| work()); } }),
            None => work(),
        }
        let (mut packets, mut rows) = (0usize, 0usize);
        for (p, r) in parts.iter().zip(results) {
            let Some(s) = r.into_inner().unwrap() else { break };
            let b = self.counters;
            if check_time { s.times.apply(&mut self.counters, &mut self.last_time); }
            let c = &mut self.counters;
            c.lz4_zero_offsets += s.zeros;
            c.packets += 1;
            c.events += s.rows as u64;
            c.out_of_geometry += s.geometry;
            c.polarity_not_binary += s.polarity;
            crate::mark(&mut self.counters, &b, p);
            packets += 1;
            rows += s.rows;
        }
        rest.drain(..packets);
        (packets, rows, Vec::new())
    }

    #[cfg(all(feature = "native-lz4", target_os = "linux", target_arch = "x86_64"))]
    fn slots_fast(&mut self, rest: &mut VecDeque<PacketRef>, slots: &mut [EventCD], workers: usize, (w, h): (u32, u32), file: &File) -> Option<(usize, usize, Vec<Held>)> {
        use std::os::fd::AsRawFd;
        let (compression, file_size, check_time) = (self.compression, self.file_size, self.check_time);
        let kk = flag_bias((w, h));
        let (mut pks, mut pre) = (Vec::new(), vec![0usize]);
        for p in rest.iter() {
            let Some(n) = self.table_rows(p) else { break };
            let at = *pre.last().unwrap();
            if n > slots.len() - at { break; }
            pks.push(unievent_lz4::FastPacket { offset: p.offset, size: p.size, elements: n as i64 });
            pre.push(at + n);
        }
        if pks.is_empty() { return None; }
        let mut meta = vec![unievent_lz4::FastMeta::default(); pks.len()];
        if !unievent_lz4::aedat_fast_run(file.as_raw_fd(), file_size, &pks, &pre, slots, &mut meta, kk, compression == Compression::Lz4High, workers) { return None; }
        let parts: Vec<PacketRef> = rest.iter().take(pks.len()).copied().collect();
        let results: Vec<Option<Slotted>> = {
            let window = (self.raw_at, &self.raw[..]);
            let (mut codec, mut raw, mut inflated) = (codec::Codecs::default(), Input::default(), Vec::new());
            let mut out = Vec::with_capacity(parts.len());
            for (i, p) in parts.iter().enumerate() {
                let m = meta[i];
                let s = if m.status == 0 {
                    let mut times = TimeSummary::default();
                    if check_time && m.events > 0 { times.first = Some(m.first_t); times.last = Some(m.last_t); }
                    Some(Slotted { rows: m.events as usize, geometry: 0, polarity: 0, zeros: m.zeros, times })
                } else {
                    slot_packet(p, &mut slots[pre[i]..pre[i + 1]], window, (file, file_size), (false, compression, check_time, kk, (w, h)), (&mut codec, &mut raw, &mut inflated))
                };
                let stop = s.is_none();
                out.push(s);
                if stop { break; }
            }
            out
        };
        let (mut packets, mut rows) = (0usize, 0usize);
        for (p, r) in parts.iter().zip(results) {
            let Some(s) = r else { break };
            let b = self.counters;
            if check_time { s.times.apply(&mut self.counters, &mut self.last_time); }
            let c = &mut self.counters;
            c.lz4_zero_offsets += s.zeros;
            c.packets += 1;
            c.events += s.rows as u64;
            c.out_of_geometry += s.geometry;
            c.polarity_not_binary += s.polarity;
            crate::mark(&mut self.counters, &b, p);
            packets += 1;
            rows += s.rows;
        }
        rest.drain(..packets);
        Some((packets, rows, Vec::new()))
    }

    /// `packets` decompressed on the workers and delivered in order on the calling thread.
    fn direct_phase<S: Sink>(&mut self, packets: VecDeque<PacketRef>, sink: &mut S, workers: usize, (w, h): (u32, u32)) {
        let none = self.compression == Compression::None;
        let compression = self.compression;
        let packet_file = self.packet_file.clone();
        // Windows seek_read updates the cursor shared with self.r, including after a worker panic.
        // Drop its hint before any such read. Tests exercise the same policy with that side effect.
        #[cfg(any(windows, test))]
        if packet_file.is_some() { self.io_position = None; }
        let file_size = self.file_size;
        let mut cursor = Vec::from(packets).into_iter();
        let mut input_spare = None;
        let mut counters = self.counters;
        let mut last_time = self.last_time;
        let check_time = self.check_time;
        let mut announced = self.announced;
        #[cfg(test)] let trace = crate::persistent_tests::trace("direct");
        #[cfg(test)] let temporal_trace = crate::temporal_tests::active();
        parallel::ordered(workers,
            |job: &mut Job| {
                let Some(p) = cursor.next() else { return false; };
                job.packet = Some(p);
                job.positioned = packet_file.is_some() && self.held(&p).is_none();
                job.error = if job.positioned { None } else {
                    self.read_into(&p, reach(&p, cursor.as_slice(), |_| true), &mut job.raw, &mut input_spare).err()
                };
                true
            }, || {
                #[cfg(test)] if let Some(trace) = &trace { trace.enter(); }
                codec::Codecs::default()
            },
            |codec, job| -> (Result<(usize, usize), String>, u64, Converted) {
                if job.positioned {
                    job.error = read_positioned(packet_file.as_ref().unwrap(), file_size, &job.packet.unwrap(), &mut job.raw).err();
                }
                if let Some(e) = &job.error { return (Err(e.clone()), 0, Converted::default()); }
                let (result, zeros) = if none { (events_vector(&job.raw), 0) } else {
                    let r = codec.expand(compression, &job.raw, &mut job.body, MAX_PACKET);
                    (r.and_then(|()| events_vector(&job.body)), codec.zero_offsets())
                };
                let times = TimeSummary {
                    #[cfg(test)] trace: temporal_trace.clone(),
                    ..TimeSummary::default()
                };
                let converted = match result {
                    Ok((start, n)) => convert(&(if none { &job.raw[..] } else { &job.body[..] })[start..start + 16 * n], (w, h), check_time, &mut job.recs, times),
                    Err(_) => Converted::default(),
                };
                (result, zeros, converted)
            },
            |job, (result, zeros, converted)| {
                let body = if none { &job.raw[..] } else { &job.body[..] };
                counters.lz4_zero_offsets += zeros;
                let b = counters;
                deliver_converted(&mut counters, &mut last_time, check_time, &mut announced, &job.packet.unwrap(), result, body, converted, &job.recs, sink);
                crate::mark(&mut counters, &b, &job.packet.unwrap());
            });
        self.counters = counters;
        self.last_time = last_time;
        self.announced = announced;
    }
}

/// One bounded body read at its table offset. Windows callers first invalidate their shared-cursor hint.
fn read_positioned(file: &File, file_size: u64, p: &PacketRef, out: &mut Input) -> Result<(), String> {
    if p.size as u64 > MAX_PACKET || p.offset.checked_add(p.size as u64).map_or(true, |e| e > file_size) {
        return Err("packet outside file".into());
    }
    let mut bytes = out.take_buffer(&mut None);
    bytes.resize(p.size as usize, 0);
    #[cfg(unix)]
    let read = { use std::os::unix::fs::FileExt; file.read_exact_at(&mut bytes, p.offset) };
    #[cfg(windows)]
    let read = { use std::os::windows::fs::FileExt; (|| {
        let mut done = 0;
        while done < bytes.len() {
            match file.seek_read(&mut bytes[done..], p.offset + done as u64) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "failed to fill whole buffer")),
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {},
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })() };
    #[cfg(not(any(unix, windows)))]
    let read: io::Result<()> = unreachable!("positioned reads are disabled on this platform");
    #[cfg(all(test, unix))] crate::worker_io_tests::record_read(file, p.offset + bytes.len() as u64);
    if read.is_err() { bytes.clear(); }
    *out = bytes.into();
    read.map_err(|e| e.to_string())
}

struct Slotted { rows: usize, geometry: u64, polarity: u64, zeros: u64, times: TimeSummary }

#[allow(clippy::type_complexity)]
fn slot_packet(p: &PacketRef, mine: &mut [EventCD], (at, window): (u64, &[u8]), (file, file_size): (&File, u64), (none, compression, check_time, kk, (w, h)): (bool, Compression, bool, u32, (u32, u32)), (codec, raw, inflated): (&mut codec::Codecs, &mut Input, &mut Vec<u8>)) -> Option<Slotted> {
    let end = p.offset.checked_add(p.size as u64)?;
    let src: &[u8] = if p.offset >= at && end <= at + window.len() as u64 {
        &window[(p.offset - at) as usize..(end - at) as usize]
    } else {
        read_positioned(file, file_size, p, raw).ok()?;
        &raw[..]
    };
    let (body, zeros): (&[u8], u64) = if none { (src, 0) } else {
        codec.expand(compression, src, inflated, MAX_PACKET).ok()?;
        (&inflated[..], codec.zero_offsets())
    };
    slot_body(body, zeros, mine, check_time, kk, (w, h))
}

#[cfg(feature = "native-lz4")]
const SLOT_BATCH: usize = 6;

#[cfg(feature = "native-lz4")]
#[allow(clippy::type_complexity)]
fn slot_batch(ps: &[PacketRef], mines: Vec<&mut [EventCD]>, (at, window): (u64, &[u8]), (file, file_size): (&File, u64), args: (bool, Compression, bool, u32, (u32, u32)), (codec, raws, bodies): (&mut codec::Codecs, &mut [Input], &mut [Vec<u8>])) -> Vec<Option<Slotted>> {
    let (_, _, check_time, kk, wh) = args;
    let n = ps.len();
    let mut zeros = vec![None; n];
    let mut content = vec![None; n];
    {
        let mut srcs: Vec<Option<&[u8]>> = Vec::with_capacity(n);
        for (p, raw) in ps.iter().zip(raws.iter_mut()) {
            let end = p.offset.checked_add(p.size as u64);
            let src = match end {
                Some(end) if p.offset >= at && end <= at + window.len() as u64 => Some(&window[(p.offset - at) as usize..(end - at) as usize]),
                Some(_) => {
                    if read_positioned(file, file_size, p, raw).is_ok() { let r: &Input = raw; Some(&r[..]) } else { None }
                }
                None => None,
            };
            srcs.push(src);
        }
        let mut blks = Vec::new();
        let mut spans = Vec::with_capacity(n);
        for (i, s) in srcs.iter().enumerate() {
            let start = blks.len();
            match s.and_then(|s| crate::lz4frame::blocks(s, &mut blks)) {
                Some((max, linked, c)) => { content[i] = Some(c); spans.push(Some((start, blks.len(), max, linked))); }
                None => { blks.truncate(start); spans.push(None); }
            }
        }
        let frames: Vec<Option<unievent_lz4::Frame<'_>>> = spans.iter().map(|s| s.map(|(a, b, max, linked)| unievent_lz4::Frame { blocks: &blks[a..b], max, linked })).collect();
        unievent_lz4::decode_frames(&frames, &mut bodies[..n], &mut zeros);
    }
    mines.into_iter().enumerate().map(|(i, mine)| {
        let len = bodies[i].len() as u64;
        match (zeros[i], content[i]) {
            (Some(z), Some(c)) if len <= MAX_PACKET && c.map_or(true, |c| c == len) => slot_body(&bodies[i], z, mine, check_time, kk, wh),
            _ => slot_packet(&ps[i], mine, (at, window), (file, file_size), args, (codec, &mut raws[i], &mut bodies[i])),
        }
    }).collect()
}

fn slot_body(body: &[u8], zeros: u64, mine: &mut [EventCD], check_time: bool, kk: u32, (w, h): (u32, u32)) -> Option<Slotted> {
    let (start, n) = events_vector(body).ok()?;
    if n != mine.len() { return None; }
    let recs = &body[start..start + 16 * n];
    let bits = if n > 0 { dv_scan_write(recs, kk, mine) } else { 0 };
    if bits & DV_NEGATIVE != 0 { return None; }
    let mut times = TimeSummary::default();
    if check_time && n > 0 {
        if bits & DV_UNORDERED == 0 {
            let (first, last) = first_last(recs);
            times.first = Some(first);
            times.last = Some(last);
        } else {
            for r in recs.chunks_exact(16) { times.observe(i64::from_le_bytes(r[..8].try_into().unwrap())); }
        }
    }
    let (geometry, polarity) = if bits & DV_FLAGGED != 0 {
        let (_, geometry, polarity) = records(recs, (w, h), |_, _, _, _| {});
        (geometry, polarity)
    } else {
        (0, 0)
    };
    Some(Slotted { rows: n, geometry, polarity, zeros, times })
}
