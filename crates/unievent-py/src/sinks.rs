//! Sinks the decoders push into. Each writes straight into pooled buffers in one of the two layouts and keeps one
//! fact the slicer needs: whether event times ever step back inside the chunk.

use crate::buf::{i64_pool, rec_pool, u16_pool, u8_pool, Buf, ChunkData, Cols, Rec, Region, Vecs};
use std::sync::Arc;
use unievent_core::{CdSpare, ClockEpoch, EventCD, Geometry, Sink, SpareRows, Timestamp};
use unievent_stream::{EventBatch, Mark, SoaSink};

/// An external trigger edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trig {
    pub t: i64,
    pub id: u8,
    pub value: bool,
}

/// A sink that collects chunks. `take` seals what it holds and starts the next buffer.
pub trait OutSink: Sink + Send + 'static {
    type Whole: OutSink;
    fn layout() -> crate::buf::Layout;
    fn create(geometry: (u16, u16), cap: usize) -> Self;
    /// Whole-file reads may use a different sink with the same output layout and owner.
    fn create_whole(geometry: (u16, u16), cap: usize) -> Self::Whole {
        Self::Whole::create(geometry, cap)
    }
    /// A fallible whole-file capacity hint; sources may know a validated bound before decoding.
    fn reserve_whole_hint(&mut self, n: usize) {
        self.reserve_events(n);
    }
    fn reserve_region(&mut self, _n: usize) {}
    /// CD events collected since the last `take`.
    fn count(&self) -> usize;
    /// The collected events as a chunk; the sink continues with an empty buffer with room for `next_cap` events.
    fn take(&mut self, next_cap: usize) -> ChunkData;
    fn detach(&mut self) {}
    /// Triggers collected since the last call.
    fn drain_triggers(&mut self) -> Vec<Trig>;
}

/// Whether `ts` continue `prev` without stepping back: folds them into `prev` and `mono`.
#[inline]
fn fold_mono(prev: &mut i64, mono: &mut bool, ts: impl Iterator<Item = i64>) {
    let (mut p, mut m) = (*prev, *mono);
    for t in ts {
        m &= t >= p;
        p = t;
    }
    (*prev, *mono) = (p, m);
}

/// Array-of-structs sink: OpenEB's 16-byte `EventCD` records. One 16-byte store per event, as `AosBatch` does, but
/// into the destination buffer itself (no 32 KiB staging array and no second copy); readers that write records in
/// place ([`Sink::cd_slots`]) write them into the destination buffer too.
pub struct AosOut {
    v: Vec<Rec>,
    geometry: (u16, u16),
    prev: i64,
    mono: bool,
    trig: Vec<Trig>,
    sparse: bool,
    words: usize,
    events: usize,
    /// Zeroed records at the end of `v` lent by `cd_slots` and not committed yet.
    lent: usize,
    init: usize,
}

impl AosOut {
    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let extra = self.v.capacity().max(4096);
        self.v.reserve(extra);
    }
    /// Slots lent and never committed are dropped: before any other write, so an abandoned loan never stands in for
    /// an event.
    fn unlend(&mut self) {
        let n = self.v.len() - self.lent;
        self.v.truncate(n);
        self.lent = 0;
    }
}

fn zeroed_recs(n: usize) -> Option<Vec<Rec>> {
    let layout = std::alloc::Layout::array::<Rec>(n).ok().filter(|l| l.size() > 0)?;
    // SAFETY: the layout has a nonzero size.
    let p = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Rec>();
    if p.is_null() {
        return None;
    }
    // SAFETY: the global allocator gave `p` with the layout of `n` records, as `Vec<Rec>` allocates, all zero (a valid
    // Rec); the length is 0.
    Some(unsafe { Vec::from_raw_parts(p, 0, n) })
}

impl Sink for AosOut {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        if self.lent != 0 {
            self.unlend();
        }
        self.mono &= t >= self.prev;
        self.prev = t;
        if self.v.capacity() - self.v.len() < 40 {
            self.grow();
        }
        let n = self.v.len();
        let k = mask.count_ones() as usize;
        let base = (y as u64) << 16 | (p as u64) << 32;
        // SAFETY: capacity - len >= 40 > 32 + 3 slots; each slot is two u64 (a Rec has no padding); the slots
        // written beyond k (dense loop) lie inside the spare capacity and are not covered by set_len.
        unsafe {
            let dst = self.v.as_mut_ptr().add(n) as *mut [u64; 2];
            let mut m = mask;
            let mut j = 0usize;
            if self.sparse {
                while m != 0 {
                    dst.add(j).write([base | x0.wrapping_add(m.trailing_zeros() as u16) as u64, t as u64]);
                    m &= m - 1;
                    j += 1;
                }
            } else {
                while j < k {
                    for s in 0..4 {
                        let x = x0.wrapping_add(m.trailing_zeros() as u16);
                        dst.add(j + s).write([base | x as u64, t as u64]);
                        m &= m.wrapping_sub(1);
                    }
                    j += 4;
                }
            }
            self.v.set_len(n + k);
        }
        self.words += 1;
        self.events += k;
    }

    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        if self.lent != 0 {
            self.unlend();
        }
        self.mono &= t >= self.prev;
        self.prev = t;
        self.v.push(Rec { x, y, p: p as i16, pad: 0, t });
    }

    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        crate::signals::checkpoint();
        unievent_core::sink::same_len(xs, ys, ps, ts);
        if self.lent != 0 {
            self.unlend();
        }
        fold_mono(&mut self.prev, &mut self.mono, ts.iter().copied());
        self.v.reserve(ts.len());
        self.v.extend(xs.iter().zip(ys).zip(ps).zip(ts).map(|(((&x, &y), &p), &t)| Rec { x, y, p: p as i16, pad: 0, t }));
    }

    fn reserve_events(&mut self, n: usize) {
        let cap = self.v.capacity();
        if cap - self.v.len() >= n {
            return;
        }
        if self.v.is_empty() {
            if let Some(v) = zeroed_recs(n) {
                rec_pool().give(std::mem::replace(&mut self.v, v));
                self.init = n;
            }
        }
        if self.v.capacity() == cap {
            let _ = self.v.try_reserve(n);
        }
        if self.v.capacity() != cap {
            unievent_stream::advise_huge_pages(&[(self.v.as_ptr() as usize, self.v.capacity() * std::mem::size_of::<Rec>())]);
        }
    }

    /// `n` zeroed records at the end of the destination buffer, as `EventCD` slots.
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        self.unlend();
        let len = self.v.len();
        self.v.reserve(n);
        if self.init < len + n {
            let from = self.init.max(len);
            unsafe { self.v.as_mut_ptr().add(from).write_bytes(0, len + n - from) };
            self.init = len + n;
        }
        unsafe { self.v.set_len(len + n) };
        self.lent = n;
        let slots = &mut self.v[len..];
        // SAFETY: Rec and EventCD have one size, alignment and field layout (asserted in buf.rs), every field an
        // integer, so every initialized Rec is a valid EventCD; padding an EventCD write leaves undefined is zeroed in
        // `cd_commit` before any Rec is read.
        Some(unsafe { &mut *(slots as *mut [Rec] as *mut [EventCD]) })
    }

    unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
        if !ordered {
            return self.cd_commit(k);
        }
        assert!(k <= self.lent, "cd_commit({k}) past the {} slots lent", self.lent);
        let start = self.v.len() - self.lent;
        self.v.truncate(k + start);
        self.lent = 0;
        if let (Some(first), Some(last)) = (self.v[start..].first(), self.v[start..].last()) {
            self.mono &= first.t >= self.prev;
            self.prev = last.t;
        }
    }

    fn cd_commit(&mut self, k: usize) {
        assert!(k <= self.lent, "cd_commit({k}) past the {} slots lent", self.lent);
        let start = self.v.len() - self.lent;
        self.v.truncate(start + k);
        self.lent = 0;
        let (mut p, mut m) = (self.prev, self.mono);
        for r in &mut self.v[start..] {
            r.pad = 0;
            m &= r.t >= p;
            p = r.t;
        }
        (self.prev, self.mono) = (p, m);
    }

    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        self.trig.push(Trig { t, id, value });
    }
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}

    #[inline(always)]
    fn flush(&mut self) {
        crate::signals::checkpoint();
        if self.words > 0 {
            self.sparse = self.events < 2 * self.words;
            self.words = 0;
            self.events = 0;
        }
    }
}

impl OutSink for AosOut {
    type Whole = WholeAosOut;
    fn layout() -> crate::buf::Layout {
        crate::buf::Layout::Aos
    }
    fn create(geometry: (u16, u16), cap: usize) -> Self {
        let (v, init) = rec_pool().take_written(cap);
        AosOut { v, geometry, prev: i64::MIN, mono: true, trig: Vec::new(), sparse: true, words: 0, events: 0, lent: 0, init }
    }
    fn count(&self) -> usize {
        self.v.len() - self.lent
    }
    fn detach(&mut self) {
        self.unlend();
        if crate::slab::owns(self.v.as_ptr().cast()).is_none() {
            return;
        }
        let (mut next, init) = rec_pool().take_written(self.v.capacity());
        next.extend_from_slice(&self.v);
        self.init = init.max(next.len());
        drop(std::mem::replace(&mut self.v, next));
    }
    fn take(&mut self, next_cap: usize) -> ChunkData {
        self.unlend();
        let (next, init) = rec_pool().take_written(next_cap);
        let v = std::mem::replace(&mut self.v, next);
        self.init = init;
        let mono = std::mem::replace(&mut self.mono, true);
        self.prev = i64::MIN;
        Vecs::Aos(v).seal(mono, self.geometry)
    }
    fn drain_triggers(&mut self) -> Vec<Trig> {
        std::mem::take(&mut self.trig)
    }
}

/// Whole-file RAW/DAT records: start with bounded, reusable scratch. A fully committed nonzero loan selects direct
/// output slots next; a short or zero commit selects scratch again, avoiding repeated zeroing of mostly unused slots.
pub struct WholeAosOut {
    out: AosOut,
    scratch: Vec<EventCD>,
    lent: usize,
    prefer_direct: bool,
    direct_loan: bool,
}

impl WholeAosOut {
    /// Cancel either owner's pending rows before another data write, loan or seal.
    fn cancel_loan(&mut self) {
        if self.lent != 0 || self.direct_loan {
            if self.direct_loan {
                self.out.unlend();
            }
            self.prefer_direct = false;
        }
        self.lent = 0;
        self.direct_loan = false;
    }
}

impl Sink for WholeAosOut {
    #[inline(always)]
    fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        self.cancel_loan();
        self.out.cd_vector(x, y, p, t, mask);
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.cancel_loan();
        self.out.cd(x, y, p, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        crate::signals::checkpoint();
        self.cancel_loan();
        self.out.cd_columns(xs, ys, ps, ts);
    }
    fn reserve_events(&mut self, n: usize) {
        self.out.reserve_events(n);
    }
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        self.cancel_loan();
        if self.prefer_direct {
            self.lent = n;
            self.direct_loan = true;
            return self.out.cd_slots(n);
        }
        let n = n.min(4096);
        if self.scratch.is_empty() && n > 0 {
            self.scratch.resize(4096, EventCD::default());
        }
        self.lent = n;
        Some(&mut self.scratch[..n])
    }
    fn cd_commit(&mut self, k: usize) {
        unsafe { self.cd_commit_written(k, false) };
    }
    unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
        assert!(k <= self.lent, "cd_commit({k}) past the {} slots lent", self.lent);
        let full = k != 0 && k == self.lent;
        if self.direct_loan {
            unsafe { self.out.cd_commit_written(k, ordered) };
        } else {
            let rows = &self.scratch[..k];
            if ordered {
                if let (Some(first), Some(last)) = (rows.first(), rows.last()) {
                    self.out.mono &= first.t >= self.out.prev;
                    self.out.prev = last.t;
                }
            } else {
                fold_mono(&mut self.out.prev, &mut self.out.mono, rows.iter().map(|r| r.t));
            }
            // Read only EventCD fields: its implicit padding may be undefined after a caller's struct assignment.
            // The exact-size iterator reserves once and initializes each final Rec, including its explicit zero pad.
            self.out.v.extend(rows.iter().map(|r| Rec { x: r.x, y: r.y, p: r.p, pad: 0, t: r.t }));
        }
        self.lent = 0;
        self.direct_loan = false;
        self.prefer_direct = full;
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        self.out.trigger(t, id, value);
    }
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32) {
        self.out.others(t, subtype, payload);
    }
    fn clock_epoch(&mut self, e: ClockEpoch, t: Timestamp) {
        self.out.clock_epoch(e, t);
    }
    fn flush(&mut self) {
        crate::signals::checkpoint();
        self.out.flush();
    }
}

impl OutSink for WholeAosOut {
    type Whole = Self;
    fn layout() -> crate::buf::Layout {
        crate::buf::Layout::Aos
    }
    fn create(geometry: (u16, u16), cap: usize) -> Self {
        let mut out = AosOut::create(geometry, cap);
        if crate::slab::owns(out.v.as_ptr().cast()).is_none() {
            if let Some((v, init)) = rec_pool().take_big() {
                rec_pool().give(std::mem::replace(&mut out.v, v));
                out.init = init;
            }
        }
        Self { out, scratch: Vec::new(), lent: 0, prefer_direct: false, direct_loan: false }
    }
    fn count(&self) -> usize {
        self.out.count()
    }
    fn take(&mut self, next_cap: usize) -> ChunkData {
        self.cancel_loan();
        self.out.take(next_cap)
    }
    fn drain_triggers(&mut self) -> Vec<Trig> {
        self.out.drain_triggers()
    }
}

/// Struct-of-arrays sink: the library's `SoaSink` (NEON expansion on aarch64) into pooled columns.
pub struct SoaOut {
    batch: EventBatch,
    geometry: (u16, u16),
    prev: i64,
    mono: bool,
    trig: Vec<Trig>,
    /// Marks of the batch already looked at.
    seen: usize,
}

impl SoaOut {
    fn adopt_big(&mut self) {
        if self.batch.len() != 0 || [self.batch.x().as_ptr().cast::<u8>(), self.batch.y().as_ptr().cast(), self.batch.t().as_ptr().cast(), self.batch.p().as_ptr().cast()].iter().any(|&q| crate::slab::owns(q).is_some()) {
            return;
        }
        let (x, y, t, p) = (u16_pool().take_big(), u16_pool().take_big(), i64_pool().take_big(), u8_pool().take_big());
        if x.is_none() && y.is_none() && t.is_none() && p.is_none() {
            return;
        }
        let g = Geometry::new(self.geometry.0, self.geometry.1);
        let (ox, oy, ot, op) = std::mem::replace(&mut self.batch, EventBatch::new(g)).into_columns();
        fn pick<T>(big: Option<(Vec<T>, usize)>, old: Vec<T>, pool: &'static crate::buf::Pool<T>) -> Vec<T> {
            match big {
                Some((v, _)) => {
                    pool.give(old);
                    v
                }
                None => old,
            }
        }
        let (nx, ny, nt, np) = (pick(x, ox, u16_pool()), pick(y, oy, u16_pool()), pick(t, ot, i64_pool()), pick(p, op, u8_pool()));
        self.batch = EventBatch::from_columns(nx, ny, nt, np, g).expect("four empty vectors have equal lengths");
    }

    fn harvest(&mut self) {
        let marks = self.batch.marks();
        for m in &marks[self.seen..] {
            if let Mark::Trigger { t, id, value } = m.mark {
                self.trig.push(Trig { t, id, value });
            }
        }
        self.seen = marks.len();
    }
}

fn new_batch(geometry: (u16, u16), cap: usize) -> EventBatch {
    EventBatch::from_columns(u16_pool().take(cap), u16_pool().take(cap), i64_pool().take(cap), u8_pool().take(cap), Geometry::new(geometry.0, geometry.1))
        .expect("four empty vectors have equal lengths")
}

impl Sink for SoaOut {
    fn places_marks_back(&self) -> bool {
        true
    }
    fn mark_back(&mut self, back: usize, mark: unievent_core::sink::RowMark) {
        SoaSink::new(&mut self.batch).mark_back(back, mark);
    }
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        self.mono &= t >= self.prev;
        self.prev = t;
        SoaSink::new(&mut self.batch).cd_vector(x0, y, p, t, mask);
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.mono &= t >= self.prev;
        self.prev = t;
        self.batch.push(x, y, p, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        crate::signals::checkpoint();
        fold_mono(&mut self.prev, &mut self.mono, ts.iter().copied());
        SoaSink::new(&mut self.batch).cd_columns(xs, ys, ps, ts);
    }
    fn reserve_events(&mut self, n: usize) {
        SoaSink::new(&mut self.batch).reserve_events(n);
    }
    /// Rows of the destination columns, written in place.
    fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> {
        crate::signals::checkpoint();
        let (x, y, p, t) = self.batch.spare_rows(n);
        // SAFETY: spare_rows reserved n rows behind each address; nothing else writes them while the spare borrows this
        // sink, and `rows_pushed` hands the batch only the rows the spare reports written (all four fields of each).
        Some(unsafe { CdSpare::new(x, y, p, t, n, self) })
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        SoaSink::new(&mut self.batch).trigger(t, id, value);
    }
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32) {
        SoaSink::new(&mut self.batch).others(t, subtype, payload);
    }
    fn clock_epoch(&mut self, e: ClockEpoch, t: Timestamp) {
        SoaSink::new(&mut self.batch).clock_epoch(e, t);
    }
    fn flush(&mut self) {
        crate::signals::checkpoint();}
    /// Its flush does nothing: chunks are sealed by `take`, never at a flush.
    fn coalesces_flushes(&self) -> bool {
        true
    }
}

impl SpareRows for SoaOut {
    /// # Safety
    /// As the trait states: only the spare of `cd_spare` calls it, with the rows it wrote.
    unsafe fn rows_pushed(&mut self, k: usize) {
        let n = self.batch.len();
        // SAFETY: the caller's contract: the spare of `cd_spare` wrote all four fields of these k rows through the
        // addresses spare_rows gave, within the room it asked for, and held this sink (and so the batch) borrowed.
        unsafe { self.batch.set_written(k) };
        fold_mono(&mut self.prev, &mut self.mono, self.batch.t()[n..].iter().copied());
    }
}

impl OutSink for SoaOut {
    fn reserve_whole_hint(&mut self, n: usize) {
        let _ = self.batch.try_reserve_exact(n);
    }

    type Whole = WholeSoaOut;
    fn layout() -> crate::buf::Layout {
        crate::buf::Layout::Soa
    }
    fn create(geometry: (u16, u16), cap: usize) -> Self {
        SoaOut { batch: new_batch(geometry, cap), geometry, prev: i64::MIN, mono: true, trig: Vec::new(), seen: 0 }
    }
    fn count(&self) -> usize {
        self.batch.len()
    }
    fn take(&mut self, next_cap: usize) -> ChunkData {
        self.harvest();
        let old = std::mem::replace(&mut self.batch, new_batch(self.geometry, next_cap));
        self.seen = 0;
        let (x, y, t, p) = old.into_columns();
        let mono = std::mem::replace(&mut self.mono, true);
        self.prev = i64::MIN;
        Vecs::Soa { x, y, p, t }.seal(mono, self.geometry)
    }
    fn drain_triggers(&mut self) -> Vec<Trig> {
        self.harvest();
        std::mem::take(&mut self.trig)
    }
}

struct Rows {
    region: Arc<Region>,
    x: *mut u16,
    y: *mut u16,
    p: *mut u8,
    t: *mut i64,
    cap: usize,
    n: usize,
    ready: usize,
}

const AHEAD: usize = 1 << 18;

impl Rows {
    #[cold]
    #[inline(never)]
    fn populate(&mut self, need: usize) {
        let end = need.max(self.ready + AHEAD).min(self.cap);
        let (a, k) = (self.ready, end - self.ready);
        self.region.populate(self.t.wrapping_add(a).cast(), k * 8);
        self.region.populate(self.x.wrapping_add(a).cast(), k * 2);
        self.region.populate(self.y.wrapping_add(a).cast(), k * 2);
        self.region.populate(self.p.wrapping_add(a), k);
        self.ready = end;
    }
}

pub struct WholeSoaOut {
    out: Option<SoaOut>,
    rows: Option<Rows>,
    bound: usize,
    loose: bool,
    first_cap: usize,
    geometry: (u16, u16),
    prev: i64,
    mono: bool,
    trig: Vec<Trig>,
}

unsafe impl Send for WholeSoaOut {}

const ROW_PAD: usize = 32;

fn up(n: usize, to: usize) -> Option<usize> {
    n.checked_add(to - 1).map(|v| v & !(to - 1))
}

impl WholeSoaOut {
    fn out(&mut self) -> &mut SoaOut {
        let (g, c) = (self.geometry, self.first_cap);
        self.out.get_or_insert_with(|| {
            let mut o = SoaOut::create(g, c);
            o.adopt_big();
            o
        })
    }

    fn hint(&mut self, n: usize, whole: bool) {
        if self.out.is_none() && self.rows.is_none() && n.checked_mul(13).is_some_and(|b| b >= 2 << 20) && region_align().is_some() {
            self.bound = self.bound.max(n);
            return;
        }
        if self.rows.is_some() {
            return;
        }
        if whole {
            self.out().reserve_whole_hint(n);
        } else {
            self.out().reserve_events(n);
        }
    }

    #[inline(always)]
    fn rows(&mut self) -> Option<&mut Rows> {
        if self.bound != 0 {
            self.map();
        }
        self.rows.as_mut()
    }

    #[cold]
    #[inline(never)]
    fn map(&mut self) {
        let n = std::mem::take(&mut self.bound);
        if let Some(r) = Self::region(n) {
            self.rows = Some(r);
        } else if !std::mem::take(&mut self.loose) {
            self.out().reserve_events(n);
        }
    }

    fn region(n: usize) -> Option<Rows> {
        let pmd = region_align()?;
        let page = crate::seal::least();
        if page == 0 {
            return None;
        }
        let cap = n.checked_add(ROW_PAD)?;
        let tb = up(cap.checked_mul(8)?, page)?;
        let xb = up(cap.checked_mul(2)?, page)?;
        let pb = up(cap, page)?;
        let bytes = up(tb.checked_add(2 * xb)?.checked_add(pb)?, pmd)?;
        let region = Arc::new(Region::map(bytes, pmd)?);
        unievent_stream::advise_huge_pages(&[(region.base() as usize, bytes)]);
        let b = region.base();
        Some(Rows { t: b.cast(), x: b.wrapping_add(tb).cast(), y: b.wrapping_add(tb + xb).cast(), p: b.wrapping_add(tb + 2 * xb), cap, n: 0, ready: 0, region })
    }

    #[cold]
    #[inline(never)]
    fn spill(&mut self) {
        let Some(r) = self.rows.take() else { return };
        let (g, c) = (self.geometry, self.first_cap);
        let mut o = SoaOut::create(g, c.max(r.n.saturating_add(r.n / 2)));
        let n = r.n;
        unsafe {
            o.cd_columns(std::slice::from_raw_parts(r.x, n), std::slice::from_raw_parts(r.y, n), std::slice::from_raw_parts(r.p, n), std::slice::from_raw_parts(r.t, n));
        }
        drop(r);
        self.out = Some(o);
    }
}

fn region_align() -> Option<usize> {
    unievent_stream::huge_page_size().or_else(|| (cfg!(target_os = "linux") && crate::seal::least() != 0).then_some(2 << 20))
}

impl Sink for WholeSoaOut {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        if let Some(r) = self.rows() {
            if r.cap - r.n >= ROW_PAD {
                let mut m = mask;
                let mut n = r.n;
                unsafe {
                    while m != 0 {
                        r.x.add(n).write(x0.wrapping_add(m.trailing_zeros() as u16));
                        r.y.add(n).write(y);
                        r.p.add(n).write(p);
                        r.t.add(n).write(t);
                        m &= m - 1;
                        n += 1;
                    }
                }
                r.n = n;
                self.mono &= t >= self.prev;
                self.prev = t;
                return;
            }
            self.spill();
        }
        self.out().cd_vector(x0, y, p, t, mask);
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        if let Some(r) = self.rows() {
            if r.n < r.cap {
                let n = r.n;
                unsafe {
                    r.x.add(n).write(x);
                    r.y.add(n).write(y);
                    r.p.add(n).write(p);
                    r.t.add(n).write(t);
                }
                r.n = n + 1;
                self.mono &= t >= self.prev;
                self.prev = t;
                return;
            }
            self.spill();
        }
        self.out().cd(x, y, p, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        crate::signals::checkpoint();
        unievent_core::sink::same_len(xs, ys, ps, ts);
        if let Some(r) = self.rows() {
            let k = ts.len();
            if r.cap - r.n >= k {
                let n = r.n;
                unsafe {
                    std::ptr::copy_nonoverlapping(xs.as_ptr(), r.x.add(n), k);
                    std::ptr::copy_nonoverlapping(ys.as_ptr(), r.y.add(n), k);
                    std::ptr::copy_nonoverlapping(ps.as_ptr(), r.p.add(n), k);
                    std::ptr::copy_nonoverlapping(ts.as_ptr(), r.t.add(n), k);
                }
                r.n = n + k;
                fold_mono(&mut self.prev, &mut self.mono, ts.iter().copied());
                return;
            }
            self.spill();
        }
        self.out().cd_columns(xs, ys, ps, ts);
    }
    fn reserve_events(&mut self, n: usize) {
        if self.rows.is_none() && self.bound == 0 {
            self.out().reserve_events(n);
        }
    }
    fn reserve_bound(&mut self, n: usize) {
        self.hint(n, false);
    }
    fn cd_spare(&mut self, k: usize) -> Option<CdSpare<'_>> {
        crate::signals::checkpoint();
        if let Some(r) = self.rows() {
            if r.cap - r.n >= k {
                let n = r.n;
                if k <= AHEAD && n + k > r.ready {
                    r.populate(n + k);
                }
                let (x, y, p, t) = (r.x.wrapping_add(n), r.y.wrapping_add(n), r.p.wrapping_add(n), r.t.wrapping_add(n));
                return Some(unsafe { CdSpare::new(x, y, p, t, k, self) });
            }
            self.spill();
        }
        self.out().cd_spare(k)
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        match &mut self.out {
            Some(o) => o.trigger(t, id, value),
            None => self.trig.push(Trig { t, id, value }),
        }
    }
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32) {
        if let Some(o) = &mut self.out {
            o.others(t, subtype, payload);
        }
    }
    fn clock_epoch(&mut self, e: ClockEpoch, t: Timestamp) {
        if let Some(o) = &mut self.out {
            o.clock_epoch(e, t);
        }
    }
    fn flush(&mut self) {
        crate::signals::checkpoint();
    }
    fn coalesces_flushes(&self) -> bool {
        true
    }
}

impl SpareRows for WholeSoaOut {
    unsafe fn rows_pushed(&mut self, k: usize) {
        let Some(r) = self.rows.as_mut() else { return };
        let n = r.n;
        r.n = n + k;
        let ts = unsafe { std::slice::from_raw_parts(r.t.add(n), k) };
        fold_mono(&mut self.prev, &mut self.mono, ts.iter().copied());
    }
}

impl OutSink for WholeSoaOut {
    type Whole = Self;
    fn layout() -> crate::buf::Layout {
        crate::buf::Layout::Soa
    }
    fn create(geometry: (u16, u16), cap: usize) -> Self {
        WholeSoaOut { out: None, rows: None, bound: 0, loose: false, first_cap: cap, geometry, prev: i64::MIN, mono: true, trig: Vec::new() }
    }
    fn reserve_whole_hint(&mut self, n: usize) {
        self.hint(n, true);
    }
    fn reserve_region(&mut self, n: usize) {
        if self.out.is_none() && self.rows.is_none() && self.bound == 0 && n.checked_mul(13).is_some_and(|b| b >= 2 << 20) && region_align().is_some() {
            self.bound = n;
            self.loose = true;
        }
    }
    fn count(&self) -> usize {
        match (&self.rows, &self.out) {
            (Some(r), _) => r.n,
            (None, Some(o)) => o.count(),
            (None, None) => 0,
        }
    }
    fn take(&mut self, next_cap: usize) -> ChunkData {
        self.bound = 0;
        if let Some(r) = self.rows.take() {
            let mono = std::mem::replace(&mut self.mono, true);
            self.prev = i64::MIN;
            let (reg, n, cap) = (r.region, r.n, r.cap);
            let cols = unsafe {
                Cols::Soa {
                    x: Buf::in_region(reg.clone(), r.x, n, cap),
                    y: Buf::in_region(reg.clone(), r.y, n, cap),
                    p: Buf::in_region(reg.clone(), r.p, n, cap),
                    t: Buf::in_region(reg, r.t, n, cap),
                }
            };
            return ChunkData { cols, mono, geometry: self.geometry };
        }
        self.first_cap = next_cap;
        self.out().take(next_cap)
    }
    fn drain_triggers(&mut self) -> Vec<Trig> {
        let mut v = std::mem::take(&mut self.trig);
        if let Some(o) = &mut self.out {
            v.extend(o.drain_triggers());
        }
        v
    }
}


#[cfg(test)]
mod loan_tests {
    use super::*;
    use unievent_core::put_cd;

    #[test]
    fn today_reused_record_loans_keep_only_committed_events() {
        let mut out = AosOut::create((640, 480), 4);
        for (i, e) in out.cd_slots(8).unwrap().iter_mut().enumerate() {
            put_cd(e, i as u16, 1, 1, 100 + i as i64);
        }
        out.cd_commit(3);
        put_cd(&mut out.cd_slots(8).unwrap()[0], 9, 1, 0, 90);
        out.cd_commit(1);
        out.cd(7, 1, 1, 95);
        let got: Vec<(u16, i64, u16)> = out.v.iter().map(|r| (r.x, r.t, r.pad)).collect();
        assert_eq!(got, [(0, 100, 0), (1, 101, 0), (2, 102, 0), (9, 90, 0), (7, 95, 0)], "LOANS_MUST_KEEP_ONLY_COMMITTED_EVENTS");
        assert!(!out.mono);
    }

    #[test]
    fn today_whole_record_reserve_lends_zeroed_rows_without_a_zeroing_pass() {
        const N: usize = 3 << 20;
        let mut out = AosOut::create((640, 480), 4);
        out.reserve_events(N);
        assert!(out.init >= N, "WHOLE_RECORD_RESERVE_MUST_START_ZEROED");
        let slots = out.cd_slots(N).unwrap();
        assert!(slots.iter().all(|e| e.x == 0 && e.y == 0 && e.p == 0 && e.t == 0), "WHOLE_RECORD_ROWS_MUST_BE_ZERO");
        put_cd(&mut slots[N - 1], 3, 4, 1, 7);
        out.cd_commit(N);
        assert_eq!((out.count(), out.v[N - 1].x, out.v[N - 1].t, out.v[0].t), (N, 3, 7, 0), "WHOLE_RECORD_ROWS_MUST_KEEP_WRITES");
    }

    #[test]
    fn today_ordered_record_commits_still_check_their_first_event() {
        let mut out = AosOut::create((640, 480), 16);
        for (ts, mono) in [([5i64, 6, 7], true), ([7, 8, 9], true), ([3, 4, 5], false), ([6, 7, 8], false)] {
            for (e, t) in out.cd_slots(3).unwrap().iter_mut().zip(ts) {
                put_cd(e, 1, 2, 1, t);
            }
            unsafe { out.cd_commit_written(3, true) };
            assert_eq!(out.mono, mono, "ORDERED_COMMIT_MUST_CHECK_ITS_FIRST_EVENT {ts:?}");
        }
        let mut whole = WholeAosOut::create((640, 480), 16);
        for ts in [[5i64, 6, 7], [3, 4, 5]] {
            for (e, t) in whole.cd_slots(3).unwrap().iter_mut().zip(ts) {
                put_cd(e, 1, 2, 1, t);
            }
            unsafe { whole.cd_commit_written(3, true) };
        }
        assert!(!whole.out.mono, "ORDERED_COMMIT_MUST_CHECK_ITS_FIRST_EVENT whole");
        assert_eq!((out.count(), whole.count()), (12, 6), "ORDERED_COMMIT_MUST_KEEP_ITS_EVENTS");
    }
}

#[cfg(test)]
mod signal_tests {
    use super::*;
    use pyo3::{prelude::*, exceptions::PyKeyboardInterrupt};

    #[test]
    fn today_direct_hdf5_whole_sinks_poll_signals() {
        // CPython assigns its main thread at initialization. Other Rust tests may
        // initialize it first, so exercise actual signal delivery in a fresh process.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "sinks::signal_tests::direct_hdf5_signal_child", "--ignored", "--nocapture"])
            .output().unwrap();
        assert!(output.status.success(), "direct whole HDF5 sinks must poll Python signals in both layouts: {} {}",
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    }

    #[test]
    #[ignore = "signal delivery runs in a dedicated child of the today test"]
    fn direct_hdf5_signal_child() {
        Python::initialize();
        Python::attach(|py| {
            py.run(c"import signal; signal.signal(signal.SIGINT, signal.default_int_handler)", None, None).unwrap();
            let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../unievent-hdf5/fixtures/tiny_1.hdf5");
            let mut interrupted = Vec::new();
            for soa in [false, true] {
                let mut reader = unievent_hdf5::Hdf5Reader::open(path).unwrap();
                let result = py.detach(|| crate::signals::run(|| {
                    crate::signals::reset_poll_clock();
                    // SAFETY: CPython's asynchronous signal flag setter is callable without the GIL.
                    unsafe { pyo3::ffi::PyErr_SetInterrupt(); }
                    if soa {
                        reader.decode_all(&mut SoaOut::create_whole((1, 1), 0)).unwrap();
                    } else {
                        reader.decode_all(&mut AosOut::create_whole((1, 1), 0)).unwrap();
                    }
                }));
                interrupted.push(result.err().is_some_and(|error| error.is_instance_of::<PyKeyboardInterrupt>(py)));
                let _ = py.check_signals();
            }
            assert_eq!(interrupted, vec![true, true], "both direct HDF5 layouts must surface KeyboardInterrupt");
        });
    }
}


#[cfg(test)]
mod whole_soa_tests {
    use super::*;

    fn feed<S: Sink>(s: &mut S, total: usize) {
        let t = |i: usize| if i == 70_000 { 5 } else { i as i64 * 3 };
        let mut i = 0;
        while i < total / 3 {
            s.cd((i % 640) as u16, (i % 480) as u16, (i & 1) as u8, t(i));
            i += 1;
        }
        s.trigger(t(i), 1, true);
        while i < 2 * total / 3 {
            let k = 1000.min(2 * total / 3 - i);
            let xs: Vec<u16> = (i..i + k).map(|j| (j % 640) as u16).collect();
            let ys: Vec<u16> = (i..i + k).map(|j| (j % 480) as u16).collect();
            let ps: Vec<u8> = (i..i + k).map(|j| (j & 1) as u8).collect();
            let ts: Vec<i64> = (i..i + k).map(t).collect();
            s.cd_columns(&xs, &ys, &ps, &ts);
            i += k;
        }
        s.trigger(t(i), 0, false);
        let k = 50_000.min(total - i);
        if let Some(mut sp) = s.cd_spare(k) {
            for j in i..i + k {
                sp.push((j % 640) as u16, (j % 480) as u16, (j & 1) as u8, t(j));
            }
        }
        i += k;
        while i < total {
            s.cd_vector(32, (i % 480) as u16, 1, t(i), 0x8000_0101);
            i += 3;
        }
    }

    fn cols(c: &ChunkData) -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>, bool) {
        let Cols::Soa { x, y, p, t } = &c.cols else { panic!("soa") };
        (x.as_slice().to_vec(), y.as_slice().to_vec(), p.as_slice().to_vec(), t.as_slice().to_vec(), c.mono)
    }

    #[test]
    fn today_whole_columns_past_their_bound_copy_once_and_keep_every_event() {
        if region_align().is_none() {
            return;
        }
        const N: usize = 300_000;
        let mut want = SoaOut::create((640, 480), 1 << 16);
        feed(&mut want, N);
        let want_trig = want.drain_triggers();
        let want = cols(&want.take(0));
        for (bound, spills) in [(200_000, true), (N, false)] {
            let mut got = SoaOut::create_whole((640, 480), 1 << 16);
            got.reserve_bound(bound);
            got.cd(0, 0, 0, 0);
            assert!(got.rows.is_some(), "WHOLE_COLUMNS_MUST_MAP_THEIR_REGION {bound}");
            let mut got = SoaOut::create_whole((640, 480), 1 << 16);
            got.reserve_bound(bound);
            feed(&mut got, N);
            assert_eq!((got.rows.is_none(), got.out.is_some()), (spills, spills), "BOUND_OVERFLOW_MUST_COPY_ONCE {bound}");
            assert_eq!(got.drain_triggers(), want_trig, "TRIGGERS_MUST_MATCH {bound}");
            assert_eq!(got.count(), want.3.len());
            let c = got.take(0);
            assert_eq!(cols(&c), want, "WHOLE_COLUMNS_MUST_MATCH {bound}");
        }
    }
}
