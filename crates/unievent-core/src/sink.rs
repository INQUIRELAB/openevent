//! The decoder output interface and its standard adapters.

use crate::event::{EventCD, Timestamp};
use core::marker::PhantomData;
use core::sync::atomic::{AtomicUsize, Ordering};
use unievent_clock::ClockEpoch;

/// Receives decoded words in stream order. No method that receives a word class has a default: every sink states
/// what it does with CD events, triggers, OTHERS words and clock epochs (I9), and with `flush`.
///
/// Every format maps onto it: an EVT 2.1 CD word and an EVT 3.0 VECT_12/12/8 group are one call with a
/// 32-bit mask; an EVT 2.0 CD word and an EVT 3.0 ADDR_X word are one call to [`Sink::cd`].
pub trait Sink {
    /// Events at `(x0 + i, y)` for every set bit `i` of `mask`, lowest bit first. `p` is 0 (OFF) or 1 (ON).
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32);

    /// One event. Defaults to a one-bit vector; sinks override it when a cheaper path exists.
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.cd_vector(x, y, p, t, 1)
    }

    /// Events `(xs[i], ys[i], ps[i], ts[i])` for every `i`, in order: the same events, in the same order, as one
    /// [`Sink::cd`] call each, which is the default. Readers that hold decoded columns (HDF5 chunks, blocks of DAT and
    /// AEDAT4 records) call it once per block; column and array sinks override it with bulk copies.
    ///
    /// # Panics
    /// If the four slices differ in length (a caller bug, never data).
    #[inline]
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        same_len(xs, ys, ps, ts);
        for (((&x, &y), &p), &t) in xs.iter().zip(ys).zip(ps).zip(ts) {
            self.cd(x, y, p, t);
        }
    }

    /// About `n` more CD events are coming: a hint a sink that stores events may use to reserve room once. Never a
    /// promise in either direction, so a sink must neither fail nor rely on it. The default does nothing.
    #[inline(always)]
    fn reserve_events(&mut self, n: usize) {
        let _ = n;
    }

    #[inline(always)]
    fn reserve_bound(&mut self, n: usize) {
        self.reserve_events(n)
    }

    /// Room for up to `n` CD events written in place, in order ([`CdSpare`]), when the sink stores columns; `None`,
    /// the default, when it does not, and the caller then uses [`Sink::cd`] or [`Sink::cd_columns`]. The rows pushed
    /// are the sink's next events, exactly as one `cd` call each.
    #[inline(always)]
    fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> {
        let _ = n;
        None
    }

    /// Up to `n` slots of the sink's record buffer, lent for writing CD events in place ([`put_cd`]); then
    /// [`Sink::cd_commit`] makes the first `k` of them the sink's next events, in order, exactly as one `cd` each, with
    /// no other call in between. A sink may lend fewer than `n` slots, and lends at least one when `n > 0`. `None`, the
    /// default, when it keeps no records; the caller then uses [`Sink::cd`].
    ///
    /// The decoder may overwrite any slot lent, including those past the `k` it commits, which then hold partial
    /// records; it never writes past the slots lent. A sink must not lend memory others read before the commit.
    #[inline(always)]
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        let _ = n;
        None
    }

    /// The first `k` slots of the last [`Sink::cd_slots`] hold events: they are the sink's next events, in order.
    ///
    /// # Panics
    /// If `k` exceeds the slots lent (a caller bug, never data).
    #[inline(always)]
    fn cd_commit(&mut self, k: usize) {
        if k > 0 {
            over_commit(k, 0);
        }
    }

    /// [`Sink::cd_commit`] for slots the caller wrote whole, with what it knows of their order.
    ///
    /// # Safety
    /// Since the last [`Sink::cd_slots`], with no other call on the sink in between, each of the first `k` slots it
    /// lent was written in full, as [`put_cd`] writes it, so no slot holds a byte left from before the loan and every padding
    /// byte is zero. When `ordered` is true, the `k` timestamps never decrease from one slot to the next; a sink may
    /// then skip its own order check within the commit, so a false claim breaks what it reports about time order.
    /// `k` past the slots lent panics, as in [`Sink::cd_commit`].
    #[inline(always)]
    unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
        let _ = ordered;
        self.cd_commit(k)
    }

    fn cd_records(&mut self, recs: &[EventCD]) {
        let mut i = 0;
        while i < recs.len() {
            let Some(slots) = self.cd_slots(recs.len() - i).filter(|s| !s.is_empty()) else {
                for e in &recs[i..] {
                    self.cd(e.x, e.y, e.p as u8, e.t);
                }
                return;
            };
            let k = slots.len();
            slots.copy_from_slice(&recs[i..i + k]);
            self.cd_commit(k);
            i += k;
        }
    }

    /// True when the slots [`Sink::cd_slots`] lends are memory the sink does not own (a caller's array): a decoder then
    /// writes only the slots it commits, so the rest keep what they held. False, the default, lets a decoder write
    /// slots past the ones it commits.
    #[inline(always)]
    fn cd_slots_keep_tail(&self) -> bool {
        false
    }

    #[inline(always)]
    fn slots_first(&self) -> bool {
        false
    }

    /// External trigger. `id` is the trigger channel; `value` the edge (true = rising).
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool);

    /// OTHERS / monitoring word (ERC counters are subtypes 0x0014 and 0x0016).
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32);

    /// A clock epoch opens: the words that follow carry ticks of `epoch`, in its unit, from `t` (I4). A decoder
    /// announces its first epoch at its first time reference, before any word it places.
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: Timestamp);

    /// End of one `decode` call: batching sinks deliver what they hold.
    fn flush(&mut self);

    /// True when [`Sink::flush`] does nothing its owner can tell apart (a destination that only collects), so a reader
    /// may write the events of several decode calls before the flushes that end them. The default, false, keeps every
    /// flush right after its own decode call's events.
    #[inline(always)]
    fn coalesces_flushes(&self) -> bool {
        false
    }

    #[inline(always)]
    fn places_marks_back(&self) -> bool {
        false
    }

    fn mark_back(&mut self, back: usize, mark: RowMark) {
        let _ = (back, mark);
        panic!("Sink::mark_back on a sink that does not place marks back")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowMark {
    Trigger { t: Timestamp, id: u8, value: bool },
    Others { t: Timestamp, subtype: u16, payload: u32 },
}

impl<S: Sink + ?Sized> Sink for &mut S {
    #[inline(always)]
    fn places_marks_back(&self) -> bool {
        (**self).places_marks_back()
    }
    #[inline(always)]
    fn mark_back(&mut self, back: usize, mark: RowMark) {
        (**self).mark_back(back, mark)
    }
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        (**self).cd_vector(x0, y, p, t, mask)
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        (**self).cd(x, y, p, t)
    }
    #[inline(always)]
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        (**self).cd_columns(xs, ys, ps, ts)
    }
    #[inline(always)]
    fn reserve_events(&mut self, n: usize) {
        (**self).reserve_events(n)
    }
    #[inline(always)]
    fn reserve_bound(&mut self, n: usize) {
        (**self).reserve_bound(n)
    }
    #[inline(always)]
    fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> {
        (**self).cd_spare(n)
    }
    #[inline(always)]
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        (**self).cd_slots(n)
    }
    #[inline(always)]
    fn cd_commit(&mut self, k: usize) {
        (**self).cd_commit(k)
    }
    #[inline(always)]
    unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
        unsafe { (**self).cd_commit_written(k, ordered) }
    }
    #[inline(always)]
    fn cd_records(&mut self, recs: &[EventCD]) {
        (**self).cd_records(recs)
    }
    #[inline(always)]
    fn cd_slots_keep_tail(&self) -> bool {
        (**self).cd_slots_keep_tail()
    }
    #[inline(always)]
    fn slots_first(&self) -> bool {
        (**self).slots_first()
    }
    #[inline(always)]
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        (**self).trigger(t, id, value)
    }
    #[inline(always)]
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32) {
        (**self).others(t, subtype, payload)
    }
    #[inline(always)]
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: Timestamp) {
        (**self).clock_epoch(epoch, t)
    }
    #[inline(always)]
    fn flush(&mut self) {
        (**self).flush()
    }
    #[inline(always)]
    fn coalesces_flushes(&self) -> bool {
        (**self).coalesces_flushes()
    }
}

/// The sink side of a [`CdSpare`], told how many rows were written when the spare is dropped.
///
/// Safe code cannot report rows that no spare wrote:
///
/// ```compile_fail,E0133
/// fn publish(sink: &mut dyn unievent_core::SpareRows) {
///     sink.rows_pushed(1);
/// }
/// ```
pub trait SpareRows {
    /// The first `k` rows lent hold written events: they are the sink's next events, in order.
    ///
    /// # Safety
    /// Called only by the [`CdSpare`] this sink lent, once, when it is dropped: all four fields of each of the first
    /// `k` rows behind the pointers given to [`CdSpare::new`] are written, `k` is at most the room given there, and
    /// nothing else wrote the sink while the spare lived.
    unsafe fn rows_pushed(&mut self, k: usize);
}

/// Column rows a sink lends for writing CD events in place ([`Sink::cd_spare`]). Rows are written in order with
/// [`CdSpare::push`]; the rows pushed become the sink's when the spare is dropped. A spare that is never dropped
/// (`mem::forget`) gives the sink nothing, and its rows stay unwritten as far as the sink knows.
pub struct CdSpare<'a> {
    x: *mut u16,
    y: *mut u16,
    p: *mut u8,
    t: *mut Timestamp,
    room: usize,
    k: usize,
    ranges: usize,
    owner: &'a mut dyn SpareRows,
}

impl<'a> CdSpare<'a> {
    /// A spare of `room` rows at `x`, `y`, `p` and `t`; dropping it tells `owner` how many rows were pushed.
    ///
    /// # Safety
    /// For `'a`, each pointer must be valid for `room` writes of its type and written by nothing else. `push` writes a
    /// row's four fields before it counts the row, so the `k` rows that [`SpareRows::rows_pushed`] reports are all
    /// written. Rows past those `k`, up to `room`, may be overwritten by the decoder too and then hold partial rows;
    /// nothing past `room` is written.
    #[inline(always)]
    pub unsafe fn new(x: *mut u16, y: *mut u16, p: *mut u8, t: *mut Timestamp, room: usize, owner: &'a mut dyn SpareRows) -> Self {
        Self { x, y, p, t, room, k: 0, ranges: 0, owner }
    }

    /// Rows still free.
    #[inline(always)]
    pub fn room(&self) -> usize {
        self.room - self.k
    }

    /// Rows pushed so far.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.k
    }

    /// Nothing pushed yet.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.k == 0
    }

    /// Writes the next row.
    ///
    /// # Panics
    /// When every row lent is written (a caller bug, never data).
    #[inline(always)]
    pub fn push(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        let k = self.k;
        if k >= self.room {
            full(self.room);
        }
        // SAFETY: k < room, and `new`'s contract makes row k writable through each pointer.
        unsafe {
            self.x.add(k).write(x);
            self.y.add(k).write(y);
            self.p.add(k).write(p);
            self.t.add(k).write(t);
        }
        self.k = k + 1;
    }

    #[inline(always)]
    pub fn next_rows(&mut self) -> (*mut u16, *mut u16, *mut u8, *mut Timestamp) {
        let k = self.k;
        unsafe { (self.x.add(k), self.y.add(k), self.p.add(k), self.t.add(k)) }
    }

    /// Counts the next `n` rows as pushed.
    ///
    /// # Safety
    /// All four fields of each of the next `n` rows behind [`CdSpare::next_rows`] are written.
    ///
    /// # Panics
    /// If `n` exceeds [`CdSpare::room`] (a caller bug, never data).
    #[inline(always)]
    pub unsafe fn assume_pushed(&mut self, n: usize) {
        assert!(n <= self.room - self.k, "CdSpare::assume_pushed: {n} rows past the {} left", self.room - self.k);
        self.k += n;
    }

    /// Appends fixed-size columns in order, counting rows only after every field is written.
    ///
    /// # Panics
    /// When fewer than `N` rows are free (a caller bug, never data).
    #[inline(always)]
    pub fn extend_columns<const N: usize>(&mut self, xs: [u16; N], ys: [u16; N], ps: [u8; N], ts: [Timestamp; N]) {
        if N == 0 { return; }
        let k = self.k;
        if N > self.room - k {
            full(self.room);
        }
        // SAFETY: N <= room - k, and `new` makes all four destination ranges writable and exclusive.
        // The by-value arrays are initialized, disjoint sources; publication follows all four copies.
        unsafe {
            core::ptr::copy_nonoverlapping(xs.as_ptr(), self.x.add(k), N);
            core::ptr::copy_nonoverlapping(ys.as_ptr(), self.y.add(k), N);
            core::ptr::copy_nonoverlapping(ps.as_ptr(), self.p.add(k), N);
            core::ptr::copy_nonoverlapping(ts.as_ptr(), self.t.add(k), N);
        }
        self.k = k + N;
    }

    /// Writes the next `n` rows, row `i` from `row(i)`, in order: one room check for all of them.
    ///
    /// # Panics
    /// When fewer than `n` rows are free (a caller bug, never data). Rows written before a panic in `row` are not
    /// counted.
    #[inline(always)]
    pub fn fill(&mut self, n: usize, mut row: impl FnMut(usize) -> (u16, u16, u8, Timestamp)) {
        let k = self.k;
        if n > self.room - k {
            full(self.room);
        }
        for i in 0..n {
            let (x, y, p, t) = row(i);
            // SAFETY: k + i < k + n <= room, and `new`'s contract makes row k + i writable through each pointer.
            unsafe {
                self.x.add(k + i).write(x);
                self.y.add(k + i).write(y);
                self.p.add(k + i).write(p);
                self.t.add(k + i).write(t);
            }
        }
        self.k = k + n;
    }

    /// The free rows as consecutive ranges ([`RowRanges::take`]), each written whole, possibly on another thread
    /// ([`RowRange::fill`]). They count only through [`CdSpare::commit`], once the ranges are gone.
    ///
    /// # Panics
    /// When every identity has been handed out (`usize::MAX - 1` calls in the process): one is never handed out twice.
    pub fn ranges(&mut self) -> RowRanges<'_> {
        let id = next_id(&RANGES);
        self.ranges = id;
        RowRanges { x: self.x, y: self.y, p: self.p, t: self.t, next: self.k, end: self.room, id, _spare: PhantomData }
    }

    /// Counts the rows of `filled` (proofs [`RowRange::fill`] returned, for ranges of this spare's last
    /// [`CdSpare::ranges`]) while each continues the rows written so far: in order, without a gap. Stops at the first
    /// that does not; returns the rows counted.
    pub fn commit(&mut self, filled: impl IntoIterator<Item = Filled>) -> usize {
        let k0 = self.k;
        for f in filled {
            if f.id != self.ranges || f.start != self.k {
                break;
            }
            self.k += f.len;
        }
        self.k - k0
    }
}

/// Source of [`CdSpare::ranges`]' identities: a proof of one call never counts for another.
static RANGES: AtomicUsize = AtomicUsize::new(1);

/// The next identity of `counter`, never one handed out before: once the counter reaches its end it refuses, where an
/// increment would wrap to identities still held by proofs.
pub(crate) fn next_id(counter: &AtomicUsize) -> usize {
    let mut id = counter.load(Ordering::Relaxed);
    loop {
        let Some(next) = id.checked_add(1) else { exhausted() };
        match counter.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return id,
            Err(now) => id = now,
        }
    }
}

#[cold]
#[inline(never)]
fn exhausted() -> ! {
    panic!("CdSpare::ranges: every identity has been handed out")
}

/// Consecutive row ranges of a [`CdSpare`], disjoint from each other ([`CdSpare::ranges`]).
pub struct RowRanges<'s> {
    x: *mut u16,
    y: *mut u16,
    p: *mut u8,
    t: *mut Timestamp,
    next: usize,
    end: usize,
    id: usize,
    _spare: PhantomData<&'s mut ()>,
}

impl<'s> RowRanges<'s> {
    /// Rows not taken yet.
    #[inline(always)]
    pub fn left(&self) -> usize {
        self.end - self.next
    }

    /// The next `n` rows, `None` when fewer are left.
    #[inline(always)]
    pub fn take(&mut self, n: usize) -> Option<RowRange<'s>> {
        if n > self.end - self.next {
            return None;
        }
        let start = self.next;
        self.next += n;
        Some(RowRange { x: self.x, y: self.y, p: self.p, t: self.t, start, len: n, id: self.id, _spare: PhantomData })
    }
}

/// `len` rows of a [`CdSpare`], written whole by [`RowRange::fill`], on any thread.
pub struct RowRange<'s> {
    x: *mut u16,
    y: *mut u16,
    p: *mut u8,
    t: *mut Timestamp,
    start: usize,
    len: usize,
    id: usize,
    _spare: PhantomData<&'s mut ()>,
}

// SAFETY: a range is the only access to its rows: ranges of one `RowRanges` never overlap, and the spare they belong
// to stays mutably borrowed while any of them lives.
unsafe impl Send for RowRange<'_> {}

impl RowRange<'_> {
    pub fn copy_columns(self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) -> Filled {
        same_len(xs, ys, ps, ts);
        assert_eq!(ts.len(), self.len, "RowRange::copy_columns: {} rows into a range of {}", ts.len(), self.len);
        unsafe {
            core::ptr::copy_nonoverlapping(xs.as_ptr(), self.x.add(self.start), self.len);
            core::ptr::copy_nonoverlapping(ys.as_ptr(), self.y.add(self.start), self.len);
            core::ptr::copy_nonoverlapping(ps.as_ptr(), self.p.add(self.start), self.len);
            core::ptr::copy_nonoverlapping(ts.as_ptr(), self.t.add(self.start), self.len);
        }
        Filled { id: self.id, start: self.start, len: self.len }
    }

    /// Rows in the range.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// No rows.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Writes every row, row `i` from `row(i)`, in order; the proof goes to [`CdSpare::commit`]. A panic in `row`
    /// leaves no proof, so none of the range's rows ever counts.
    #[inline(always)]
    pub fn fill(self, mut row: impl FnMut(usize) -> (u16, u16, u8, Timestamp)) -> Filled {
        for i in 0..self.len {
            let (x, y, p, t) = row(i);
            let k = self.start + i;
            // SAFETY: k < start + len <= the spare's room (`RowRanges::take`), and `CdSpare::new`'s contract makes
            // row k writable through each pointer; no other range or the spare reaches it while this range lives.
            unsafe {
                self.x.add(k).write(x);
                self.y.add(k).write(y);
                self.p.add(k).write(p);
                self.t.add(k).write(t);
            }
        }
        Filled { id: self.id, start: self.start, len: self.len }
    }
}

/// Proof that a [`RowRange`] was written whole: made only by [`RowRange::fill`].
#[derive(Debug)]
pub struct Filled {
    id: usize,
    start: usize,
    len: usize,
}

impl Drop for CdSpare<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: `push`, `extend_columns`, `fill` and `commit` count a row only once its four fields are written, never past `room`, and
        // the spare holds its owner borrowed for as long as it lives.
        unsafe { self.owner.rows_pushed(self.k) }
    }
}

/// Writes one CD event into a slot lent by [`Sink::cd_slots`]: two 8-byte stores, padding zeroed.
#[inline(always)]
pub fn put_cd(slot: &mut EventCD, x: u16, y: u16, p: u8, t: Timestamp) {
    let slot: *mut EventCD = slot;
    // SAFETY: EventCD is repr(C), 16 bytes, align 8 (asserted in event.rs), the size and alignment of [u64; 2]; the
    // slot is a unique borrow, written whole; every bit pattern written is a valid EventCD with x, y, p at offsets 0,
    // 2, 4 and zero padding.
    unsafe { slot.cast::<[u64; 2]>().write([pack(x, y, p), t as u64]) }
}

#[cold]
#[inline(never)]
fn over_commit(k: usize, lent: usize) -> ! {
    panic!("cd_commit({k}) past the {lent} slots lent")
}

#[cold]
#[inline(never)]
fn full(room: usize) -> ! {
    panic!("CdSpare: every one of its {room} rows is written")
}

/// [`Sink::cd_columns`]' length check: the four columns of one block must have equal lengths.
#[inline(always)]
#[track_caller]
pub fn same_len(xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
    let n = ts.len();
    if xs.len() != n || ys.len() != n || ps.len() != n {
        unequal(xs.len(), ys.len(), ps.len(), n);
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn unequal(x: usize, y: usize, p: usize, t: usize) -> ! {
    panic!("cd_columns: columns of unequal length (x {x}, y {y}, p {p}, t {t})")
}

/// The word classes a CD-only sink received and did not deliver, counted so that none goes unaccounted (I9).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Excluded {
    pub triggers: u64,
    pub others: u64,
    pub epochs: u64,
}

impl Excluded {
    const NONE: Excluded = Excluded { triggers: 0, others: 0, epochs: 0 };
}

/// Counts one excluded word, out of line: only the counter's address reaches the call, so the sink's other state
/// stays in registers through the decode loop, and the counters add no loop-carried register to it.
#[cold]
#[inline(never)]
fn bump(n: &mut u64) {
    *n += 1;
}

/// Calls `f(x, y, p, t)` once per CD event; inlined into the decode loop. CD only: triggers, OTHERS words and clock
/// epochs do not reach `f`, and [`Each::excluded`] counts them (use [`CountSink`] or the stream crate's batch sink to
/// keep them). Built with [`Each()`](fn@Each) or [`Each::new`].
pub struct Each<F> {
    pub f: F,
    excluded: Excluded,
}

/// `Each(f)`: the constructor under the type's name, so `Each(f)` as written for the former tuple struct still
/// builds. Field and pattern access changed: `sink.0` is now `sink.f` (or [`Each::into_inner`]), and `let Each(f) =
/// sink` no longer matches.
#[allow(non_snake_case)]
#[inline(always)]
pub const fn Each<F>(f: F) -> Each<F> {
    Each::new(f)
}

impl<F> Each<F> {
    pub const fn new(f: F) -> Self {
        Self { f, excluded: Excluded::NONE }
    }
    /// The triggers, OTHERS words and clock epochs received and not delivered to `f`.
    pub fn excluded(&self) -> Excluded {
        self.excluded
    }
    /// The callback, as the former tuple struct's `.0`.
    pub fn into_inner(self) -> F {
        self.f
    }
}

impl<F: FnMut(u16, u16, u8, Timestamp)> Sink for Each<F> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        // A full mask (dense bursts) is a counted loop: no bit-scan/clear dependency chain, and the compiler can
        // unroll it and keep `f`'s state in registers. Same events, same order as the general loop below.
        if mask == u32::MAX {
            for b in 0..32u16 {
                (self.f)(x0.wrapping_add(b), y, p, t);
            }
            return;
        }
        if mask & mask.wrapping_sub(1) == 0 {
            if mask != 0 {
                (self.f)(x0.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            }
            return;
        }
        while mask != 0 {
            let b = mask.trailing_zeros() as u16;
            mask &= mask - 1;
            (self.f)(x0.wrapping_add(b), y, p, t);
        }
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        (self.f)(x, y, p, t)
    }
    #[inline(always)]
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {
        bump(&mut self.excluded.triggers);
    }
    #[inline(always)]
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {
        bump(&mut self.excluded.others);
    }
    #[inline(always)]
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {
        bump(&mut self.excluded.epochs);
    }
    fn flush(&mut self) {}
}

/// Counts every word class without expanding masks (the cheapest consumer; used for throughput baselines).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CountSink {
    pub events: u64,
    pub on: u64,
    pub calls: u64,
    pub triggers: u64,
    pub others: u64,
    pub epochs: u64,
    pub last_t: Timestamp,
}

impl Sink for CountSink {
    #[inline(always)]
    fn cd_vector(&mut self, _x0: u16, _y: u16, p: u8, t: Timestamp, mask: u32) {
        let k = mask.count_ones() as u64;
        self.events += k;
        self.on += k * p as u64;
        self.calls += 1;
        self.last_t = t;
    }
    #[inline(always)]
    fn trigger(&mut self, _t: Timestamp, _id: u8, _value: bool) {
        self.triggers += 1;
    }
    #[inline(always)]
    fn others(&mut self, _t: Timestamp, _subtype: u16, _payload: u32) {
        self.others += 1;
    }
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {
        self.epochs += 1;
    }
    fn flush(&mut self) {}
}

/// Events per [`AosBatch`] delivery with the inline buffer. 2048 x 16 B = 32 KiB, inside a Cortex-A76 L1 data cache.
pub const AOS_BATCH: usize = 2048;

/// The buffer [`AosBatch::new`] holds inline (33 KiB); [`AosBatch::with_buffer`] takes a smaller or caller-owned one.
pub type AosInline = [EventCD; AOS_BATCH + 32];

/// Collects CD events into OpenEB-layout [`EventCD`] arrays and calls `f(&[EventCD])` with 1..=limit+31 events, where
/// `limit` is [`AOS_BATCH`] for the inline buffer and 32 less than the length of a buffer the caller supplies. Mask
/// expansion as in genx_rs: one 16-byte store per event, a 4-wide unchecked loop on dense data. CD only, as OpenEB's
/// CD callback: triggers, OTHERS words and clock epochs do not reach `f`, and [`AosBatch::excluded`] counts them.
pub struct AosBatch<F, B = AosInline> {
    pub f: F,
    n: usize,
    sparse: bool,
    words: usize,
    events: usize,
    limit: usize,
    /// Slots lent by the last `cd_slots`.
    lent: usize,
    excluded: Excluded,
    buf: B,
}

impl<F: FnMut(&[EventCD])> AosBatch<F> {
    pub fn new(f: F) -> Self {
        Self::with_buffer(f, [EventCD::default(); AOS_BATCH + 32])
    }
}

impl<F: FnMut(&[EventCD]), B: AsMut<[EventCD]>> AosBatch<F, B> {
    /// Collects into `buf` (a slice, an array, or an owned buffer the caller sizes for its stack or heap) and delivers
    /// once `buf.len() - 32` events are held: the last 32 slots take the vector that crosses that point.
    ///
    /// # Panics
    /// If `buf` holds fewer than 33 events.
    pub fn with_buffer(f: F, mut buf: B) -> Self {
        let len = buf.as_mut().len();
        assert!(len > 32, "AosBatch buffer of {len} events: at least 33 needed");
        Self { f, n: 0, sparse: true, words: 0, events: 0, limit: len - 32, lent: 0, excluded: Excluded::NONE, buf }
    }

    /// The triggers, OTHERS words and clock epochs received and not delivered to `f`.
    pub fn excluded(&self) -> Excluded {
        self.excluded
    }

    /// Out of line: once per batch, and the callback stays out of the decode loop. The buffer is empty before the
    /// callback runs, so a callback that panics leaves the sink in its state between calls.
    #[inline(never)]
    fn deliver(&mut self) {
        let n = core::mem::take(&mut self.n);
        if n > 0 {
            (self.f)(&self.buf.as_mut()[..n]);
        }
    }
}

#[inline(always)]
const fn pack(x: u16, y: u16, p: u8) -> u64 {
    let (x, y, p) = (x as u64, y as u64, p as u64);
    if cfg!(target_endian = "little") {
        x | y << 16 | p << 32
    } else {
        x << 48 | y << 32 | p << 16
    }
}

impl<F: FnMut(&[EventCD]), B: AsMut<[EventCD]>> Sink for AosBatch<F, B> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        let n = self.n;
        // a checked borrow of the 32 slots: the buffer `as_mut` returns now may be shorter than the one `limit` was
        // taken from
        let dst = self.buf.as_mut()[n..n + 32].as_mut_ptr().cast::<[u64; 2]>();
        // SAFETY (for both writes below): EventCD is repr(C), 16 bytes, align 8 (asserted in event.rs), the same size
        // and alignment as [u64; 2]; each index is masked into the 32 slots just borrowed; the slots are only written,
        // through the raw pointer, so their padding (uninitialized in a defaulted buffer) is never read or referenced
        // as integers; every bit pattern written is a valid EventCD, and `pack` puts x, y, p at offsets 0, 2, 4.
        let base = pack(0, y, p);
        let mut m = mask;
        let mut j = 0;
        // the sparse loop counts the events it writes: no popcount (a long sequence on the baseline x86-64 ISA)
        if self.sparse {
            while m != 0 {
                unsafe { dst.add(j & 31).write([base | pack(x0.wrapping_add(m.trailing_zeros() as u16), 0, 0), t as u64]) };
                m &= m - 1;
                j += 1;
            }
        } else {
            let k = mask.count_ones() as usize;
            while j < k {
                for s in 0..4 {
                    let x = x0.wrapping_add(m.trailing_zeros() as u16);
                    unsafe { dst.add((j + s) & 31).write([base | pack(x, 0, 0), t as u64]) };
                    m &= m.wrapping_sub(1);
                }
                j += 4;
            }
            j = k;
        }
        self.n += j;
        self.words += 1;
        self.events += j;
        if self.n >= self.limit {
            self.deliver();
        }
    }
    /// One 16-byte store: no mask. Between calls `n < limit`, so slot `n` lies inside the buffer.
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        let n = self.n;
        let slot: *mut EventCD = &mut self.buf.as_mut()[n];
        // SAFETY: as in `cd_vector`: the slot is only written, as two u64 (EventCD's size and alignment), and every bit
        // pattern written is a valid EventCD with x, y, p at offsets 0, 2, 4 and zero padding.
        unsafe { slot.cast::<[u64; 2]>().write([pack(x, y, p), t as u64]) };
        self.n = n + 1;
        if self.n >= self.limit {
            self.deliver();
        }
    }
    /// Slots `n..` of the buffer, at most up to `limit`: at least one, as `n < limit` between calls.
    #[inline(always)]
    fn cd_slots(&mut self, k: usize) -> Option<&mut [EventCD]> {
        let n = self.n;
        let m = (self.limit - n).min(k);
        self.lent = m;
        Some(&mut self.buf.as_mut()[n..n + m])
    }
    #[inline(always)]
    fn cd_commit(&mut self, k: usize) {
        if k > self.lent {
            over_commit(k, self.lent);
        }
        self.lent = 0;
        self.n += k;
        if self.n >= self.limit {
            self.deliver();
        }
    }
    fn cd_records(&mut self, recs: &[EventCD]) {
        self.deliver();
        for c in recs.chunks(self.limit) {
            (self.f)(c);
        }
    }
    /// Packs up to `limit - n` events per pass straight into the buffer, delivering at `limit`.
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        same_len(xs, ys, ps, ts);
        let mut i = 0;
        while i < ts.len() {
            let n = self.n;
            let k = (self.limit - n).min(ts.len() - i);
            let dst = &mut self.buf.as_mut()[n..n + k];
            for ((((d, &x), &y), &p), &t) in dst.iter_mut().zip(&xs[i..i + k]).zip(&ys[i..i + k]).zip(&ps[i..i + k]).zip(&ts[i..i + k]) {
                let d: *mut EventCD = d;
                // SAFETY: as in `cd`.
                unsafe { d.cast::<[u64; 2]>().write([pack(x, y, p), t as u64]) };
            }
            self.n = n + k;
            i += k;
            if self.n >= self.limit {
                self.deliver();
            }
        }
    }
    #[inline(always)]
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {
        bump(&mut self.excluded.triggers);
    }
    #[inline(always)]
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {
        bump(&mut self.excluded.others);
    }
    #[inline(always)]
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {
        bump(&mut self.excluded.epochs);
    }
    #[inline(always)]
    fn flush(&mut self) {
        if self.words > 0 {
            self.sparse = self.events < 2 * self.words;
            (self.words, self.events) = (0, 0);
        }
        self.deliver();
    }
}
