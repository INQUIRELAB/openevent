//! Struct-of-arrays event storage. Each CD column is one contiguous buffer that maps 1:1 onto an Arrow primitive
//! array (`x: UInt16`, `y: UInt16`, `t: Int64` = timestamp[us], `p: UInt8`), so export is zero-copy. The other word
//! classes a decoder emits are [`Mark`]s placed between the CD rows, in stream order.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
#[cfg(feature = "alloc")]
use unievent_core::{CdSpare, ClockEpoch, Sink, SpareRows};
use unievent_core::{Geometry, Timestamp};

/// A decoded word that is not a CD event.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// External trigger edge on channel `id` (`value`: rising).
    Trigger { t: Timestamp, id: u8, value: bool },
    /// OTHERS / monitoring word.
    Others { t: Timestamp, subtype: u16, payload: u32 },
    /// The CD rows from here on carry ticks of `epoch`, in its unit.
    Epoch { t: Timestamp, epoch: ClockEpoch },
}

/// A mark and its place: it came after the batch's first `row` CD events and before the next.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub row: usize,
    pub mark: Mark,
}

/// Owned events: one column per CD field (13 bytes per event, vs 16 for the AoS `EventCD`), the marks in stream
/// order, and the clock epoch in effect before the first `Epoch` mark (`None`: not announced).
///
/// The columns are private: every method keeps them the same length, and [`SoaSink`] relies on that before it
/// writes into spare capacity. Read them with [`EventBatch::x`] (etc.) or [`EventBatch::as_slice`]; build a batch
/// from vectors with [`EventBatch::from_columns`], which checks the lengths.
///
/// ```compile_fail
/// // Safe code cannot make the columns unequal:
/// let mut b = unievent_stream::EventBatch::new(unievent_core::Geometry::new(4, 4));
/// b.t.push(1);
/// ```
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventBatch {
    x: Vec<u16>,
    y: Vec<u16>,
    t: Vec<Timestamp>,
    p: Vec<u8>,
    marks: Vec<Placed>,
    epoch: Option<ClockEpoch>,
    pub geometry: Geometry,
}

/// Borrowed columns (from an [`EventBatch`], a numpy array or an Arrow buffer). Representations take this.
#[derive(Clone, Copy, Debug)]
pub struct EventSlice<'a> {
    pub x: &'a [u16],
    pub y: &'a [u16],
    pub t: &'a [Timestamp],
    pub p: &'a [u8],
    pub geometry: Geometry,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchError {
    LengthMismatch { x: usize, y: usize, t: usize, p: usize },
    /// Index of the first offending event and its value (before any narrowing).
    XOutOfRange { index: usize, value: i64 },
    YOutOfRange { index: usize, value: i64 },
    BadPolarity { index: usize, value: i64 },
    TimeNotSorted { index: usize },
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BatchError::LengthMismatch { x, y, t, p } => write!(f, "event columns of unequal length: x {x}, y {y}, t {t}, p {p}"),
            BatchError::XOutOfRange { index, value } => write!(f, "event {index}: x = {value} outside the geometry"),
            BatchError::YOutOfRange { index, value } => write!(f, "event {index}: y = {value} outside the geometry"),
            BatchError::BadPolarity { index, value } => write!(f, "event {index}: polarity {value}, not 0 or 1"),
            BatchError::TimeNotSorted { index } => write!(f, "event {index}: time earlier than the event before it"),
        }
    }
}

impl core::error::Error for BatchError {}

#[cfg(feature = "alloc")]
impl EventBatch {
    pub fn new(geometry: Geometry) -> Self {
        Self::with_capacity(geometry, 0)
    }

    pub fn with_capacity(geometry: Geometry, n: usize) -> Self {
        let (x, y, t, p) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let b = Self { x, y, t, p, marks: Vec::new(), epoch: None, geometry };
        b.advise_grown([0; 4]);
        b
    }

    pub fn capacity_bytes(&self) -> usize {
        let [x, y, t, p] = self.caps();
        (x + y) * core::mem::size_of::<u16>() + t * core::mem::size_of::<Timestamp>() + p
    }

    /// The columns' capacities.
    #[inline]
    fn caps(&self) -> [usize; 4] {
        [self.x.capacity(), self.y.capacity(), self.t.capacity(), self.p.capacity()]
    }

    /// The columns whose capacity is no longer `before` (fresh storage) ask for huge pages together
    /// (the internal huge-page allocator).
    #[inline]
    fn advise_grown(&self, before: [usize; 4]) {
        let now = self.caps();
        if now == before {
            return;
        }
        let fresh = |i: usize, p: usize, size: usize| if now[i] != before[i] { (p, now[i] * size) } else { (0, 0) };
        crate::huge::advise(&[fresh(0, self.x.as_ptr() as usize, 2), fresh(1, self.y.as_ptr() as usize, 2), fresh(2, self.t.as_ptr() as usize, 8), fresh(3, self.p.as_ptr() as usize, 1)]);
    }

    /// Checked construction from wide integer columns: every value is range-checked BEFORE narrowing, so an
    /// out-of-range coordinate is an error, never a silent wrap.
    /// Column order is `(x, y, t, p)`, matching [`Self::from_columns`] and [`Self::into_columns`].
    pub fn try_from_wide_columns(x: &[i64], y: &[i64], t: &[i64], p: &[i64], geometry: Geometry, require_sorted: bool) -> Result<Self, BatchError> {
        if !(x.len() == t.len() && y.len() == t.len() && p.len() == t.len()) {
            return Err(BatchError::LengthMismatch { x: x.len(), y: y.len(), t: t.len(), p: p.len() });
        }
        for i in 0..t.len() {
            if x[i] < 0 || x[i] >= geometry.width as i64 {
                return Err(BatchError::XOutOfRange { index: i, value: x[i] });
            }
            if y[i] < 0 || y[i] >= geometry.height as i64 {
                return Err(BatchError::YOutOfRange { index: i, value: y[i] });
            }
            if p[i] != 0 && p[i] != 1 {
                return Err(BatchError::BadPolarity { index: i, value: p[i] });
            }
            if require_sorted && i > 0 && t[i] < t[i - 1] {
                return Err(BatchError::TimeNotSorted { index: i });
            }
        }
        Ok(Self {
            x: x.iter().map(|&v| v as u16).collect(),
            y: y.iter().map(|&v| v as u16).collect(),
            t: t.to_vec(),
            p: p.iter().map(|&v| v as u8).collect(),
            marks: Vec::new(),
            epoch: None,
            geometry,
        })
    }

    /// Compatibility constructor in the historical `(t, x, y, p)` order.
    #[deprecated(since = "1.0.0", note = "use try_from_wide_columns(x, y, t, p, geometry, require_sorted)")]
    pub fn try_from_wide(t: &[i64], x: &[i64], y: &[i64], p: &[i64], geometry: Geometry, require_sorted: bool) -> Result<Self, BatchError> {
        Self::try_from_wide_columns(x, y, t, p, geometry, require_sorted)
    }

    /// Takes ownership of four columns; they must have equal lengths (values are not checked: see
    /// [`EventBatch::validate`]).
    pub fn from_columns(x: Vec<u16>, y: Vec<u16>, t: Vec<Timestamp>, p: Vec<u8>, geometry: Geometry) -> Result<Self, BatchError> {
        if !(x.len() == t.len() && y.len() == t.len() && p.len() == t.len()) {
            return Err(BatchError::LengthMismatch { x: x.len(), y: y.len(), t: t.len(), p: p.len() });
        }
        Ok(Self { x, y, t, p, marks: Vec::new(), epoch: None, geometry })
    }

    /// Announces `epoch` before row 0, as a sink's `clock_epoch` before the first event would.
    pub fn open_epoch(&mut self, epoch: ClockEpoch, t: Timestamp) {
        self.marks.insert(0, Placed { row: 0, mark: Mark::Epoch { t, epoch } });
    }

    /// The CD columns `(x, y, t, p)`, for zero-copy export.
    pub fn into_columns(self) -> (Vec<u16>, Vec<u16>, Vec<Timestamp>, Vec<u8>) {
        (self.x, self.y, self.t, self.p)
    }

    #[inline]
    pub fn x(&self) -> &[u16] {
        &self.x
    }
    #[inline]
    pub fn y(&self) -> &[u16] {
        &self.y
    }
    #[inline]
    pub fn t(&self) -> &[Timestamp] {
        &self.t
    }
    #[inline]
    pub fn p(&self) -> &[u8] {
        &self.p
    }

    /// Triggers, OTHERS words and clock epochs, in stream order.
    pub fn marks(&self) -> &[Placed] {
        &self.marks
    }

    /// The clock epoch of CD row `row`'s ticks (`None`: not announced).
    pub fn epoch_at(&self, row: usize) -> Option<ClockEpoch> {
        let opened = self.marks.iter().rev().filter(|m| m.row <= row).find_map(|m| match m.mark {
            Mark::Epoch { epoch, .. } => Some(epoch),
            _ => None,
        });
        opened.or(self.epoch)
    }

    /// CD events.
    #[inline]
    pub fn len(&self) -> usize {
        self.t.len()
    }
    /// Keeps the first `n` CD events and the marks before the rest.
    pub fn truncate(&mut self, n: usize) {
        self.x.truncate(n);
        self.y.truncate(n);
        self.t.truncate(n);
        self.p.truncate(n);
        self.marks.retain(|m| m.row <= n);
    }
    /// No CD event and no mark.
    pub fn is_empty(&self) -> bool {
        self.t.is_empty() && self.marks.is_empty()
    }
    /// Empties the batch for the stream's next events, which continue in the epoch in effect at its end.
    pub fn clear(&mut self) {
        self.epoch = self.epoch_at(self.len());
        self.x.clear();
        self.y.clear();
        self.t.clear();
        self.p.clear();
        self.marks.clear();
    }
    /// Empties the batch for another recording of `geometry`: no event, mark or clock epoch carries over, and the
    /// columns keep their capacity, so decoding into it again writes memory already mapped.
    pub fn reset(&mut self, geometry: Geometry) {
        self.clear();
        self.epoch = None;
        self.geometry = geometry;
    }
    /// Fallibly reserves room for `n` additional rows in every column, preserving their lengths and values.
    pub fn try_reserve_exact(&mut self, n: usize) -> Result<(), alloc::collections::TryReserveError> {
        let before = self.caps();
        let result = self.x.try_reserve_exact(n)
            .and_then(|_| self.y.try_reserve_exact(n))
            .and_then(|_| self.p.try_reserve_exact(n))
            .and_then(|_| self.t.try_reserve_exact(n));
        self.advise_grown(before);
        result
    }

    pub fn reserve(&mut self, n: usize) {
        let before = self.caps();
        self.x.reserve(n);
        self.y.reserve(n);
        self.t.reserve(n);
        self.p.reserve(n);
        self.advise_grown(before);
    }
    /// Room for `k` more rows, and the address of the next row of x, y, p and t: for a sink that keeps its events in a
    /// batch and lends rows for writing in place ([`CdSpare::new`]). [`EventBatch::set_written`] makes the rows written
    /// the batch's events.
    pub fn spare_rows(&mut self, k: usize) -> (*mut u16, *mut u16, *mut u8, *mut Timestamp) {
        self.reserve(k);
        let n = self.len();
        (self.x.as_mut_ptr().wrapping_add(n), self.y.as_mut_ptr().wrapping_add(n), self.p.as_mut_ptr().wrapping_add(n), self.t.as_mut_ptr().wrapping_add(n))
    }
    /// The `k` rows after the last become the batch's events.
    ///
    /// # Safety
    /// All four fields of each of those rows were written through the addresses the last [`EventBatch::spare_rows`]
    /// call returned, `k` is at most the room it asked for, and nothing changed the batch since.
    pub unsafe fn set_written(&mut self, k: usize) {
        let n = self.len() + k;
        // SAFETY: the caller wrote rows len..n of every column inside the capacity spare_rows reserved.
        unsafe {
            self.x.set_len(n);
            self.y.set_len(n);
            self.p.set_len(n);
            self.t.set_len(n);
        }
    }
    #[inline]
    pub fn push(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.x.push(x);
        self.y.push(y);
        self.p.push(p);
        self.t.push(t);
    }

    pub fn as_slice(&self) -> EventSlice<'_> {
        EventSlice { x: &self.x, y: &self.y, t: &self.t, p: &self.p, geometry: self.geometry }
    }

    fn mark(&mut self, mark: Mark) {
        self.marks.push(Placed { row: self.t.len(), mark });
    }

    pub fn mark_back(&mut self, back: usize, mark: Mark) {
        let row = self.t.len().checked_sub(back).expect("EventBatch::mark_back: more rows back than the batch holds");
        assert!(self.marks.last().map_or(true, |m| m.row <= row), "EventBatch::mark_back: before an earlier mark");
        self.marks.push(Placed { row, mark });
    }

    /// Checks the invariants a decoder or filter promises (equal lengths, in-geometry pixels, p in {0,1}).
    pub fn validate(&self, require_sorted: bool) -> Result<(), BatchError> {
        self.as_slice().validate(require_sorted)
    }
}

impl<'a> EventSlice<'a> {
    pub fn len(&self) -> usize {
        self.t.len()
    }
    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }
    pub fn validate(&self, require_sorted: bool) -> Result<(), BatchError> {
        let n = self.t.len();
        if self.x.len() != n || self.y.len() != n || self.p.len() != n {
            return Err(BatchError::LengthMismatch { x: self.x.len(), y: self.y.len(), t: n, p: self.p.len() });
        }
        for i in 0..n {
            if self.x[i] >= self.geometry.width {
                return Err(BatchError::XOutOfRange { index: i, value: self.x[i] as i64 });
            }
            if self.y[i] >= self.geometry.height {
                return Err(BatchError::YOutOfRange { index: i, value: self.y[i] as i64 });
            }
            if self.p[i] > 1 {
                return Err(BatchError::BadPolarity { index: i, value: self.p[i] as i64 });
            }
            if require_sorted && i > 0 && self.t[i] < self.t[i - 1] {
                return Err(BatchError::TimeNotSorted { index: i });
            }
        }
        Ok(())
    }
    /// Sub-range of events `[a, b)`.
    pub fn range(&self, a: usize, b: usize) -> EventSlice<'a> {
        EventSlice { x: &self.x[a..b], y: &self.y[a..b], t: &self.t[a..b], p: &self.p[a..b], geometry: self.geometry }
    }
}

/// Set-bit positions of every byte value, ascending, zero-padded to 8.
#[cfg(feature = "alloc")]
static BIT_POS: [[u8; 8]; 256] = {
    let mut t = [[0u8; 8]; 256];
    let mut b = 0;
    while b < 256 {
        let (mut i, mut j) = (0, 0);
        while i < 8 {
            if b & (1 << i) != 0 {
                t[b][j] = i as u8;
                j += 1;
            }
            i += 1;
        }
        b += 1;
    }
    t
};

/// Dense-word expansion with NEON: per mask byte, widen its 8 bit positions to u16, add the base x and store 8
/// lanes (lanes past the byte's popcount are overwritten by the next byte or left as scratch); then splat y, p and
/// t over 32 slots.
///
/// # Safety
/// Each pointer must have 32 writable elements.
#[cfg(all(feature = "alloc", target_arch = "aarch64"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dense_fill_neon(px: *mut u16, py: *mut u16, pp: *mut u8, pt: *mut i64, x0: u16, y: u16, p: u8, t: i64, mask: u32) {
    use core::arch::aarch64::*;
    // SAFETY: the caller guarantees 32 writable elements behind each pointer; j + 8 <= 32 for every byte.
    unsafe {
        let mut j = 0usize;
        for byte in 0..4u32 {
            let m = ((mask >> (8 * byte)) & 0xFF) as usize;
            let v = vaddq_u16(vmovl_u8(vld1_u8(BIT_POS[m].as_ptr())), vdupq_n_u16(x0.wrapping_add(8 * byte as u16)));
            vst1q_u16(px.add(j), v);
            j += BIT_COUNT[m] as usize;
        }
        let vy = vdupq_n_u16(y);
        for i in 0..4 {
            vst1q_u16(py.add(8 * i), vy);
        }
        let vp = vdupq_n_u8(p);
        vst1q_u8(pp, vp);
        vst1q_u8(pp.add(16), vp);
        let vt = vdupq_n_s64(t);
        for i in 0..16 {
            vst1q_s64(pt.add(2 * i), vt);
        }
    }
}

/// Population count of every byte value.
#[cfg(all(feature = "alloc", target_arch = "aarch64"))]
static BIT_COUNT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut b = 0;
    while b < 256 {
        t[b] = (b as u8).count_ones() as u8;
        b += 1;
    }
    t
};

/// Appends decoded events to an [`EventBatch`] (mask expanded once, columns written directly) and every other word
/// class as a [`Mark`]: nothing a decoder emits is dropped.
///
/// The sink writes rows into the columns' spare capacity through pointers it caches with their common capacity, and
/// sets the four lengths at the end of every call, so between calls the batch holds every event the sink took (a
/// forgotten sink included). A row's four fields are all written before the lengths pass it, so no length covers
/// unwritten memory, during an unwind included.
#[cfg(feature = "alloc")]
pub struct SoaSink<'a> {
    batch: &'a mut EventBatch,
    /// Rows written: every column's length between calls.
    n: usize,
    /// Rows all four columns can hold, as of the pointers below.
    cap: usize,
    px: *mut u16,
    py: *mut u16,
    pp: *mut u8,
    pt: *mut Timestamp,
}

// SAFETY: the pointers point into the columns of the batch the sink borrows exclusively, so the sink may move to or be
// shared with another thread exactly as that `&mut EventBatch` may.
#[cfg(feature = "alloc")]
unsafe impl Send for SoaSink<'_> {}
#[cfg(feature = "alloc")]
unsafe impl Sync for SoaSink<'_> {}

#[cfg(feature = "alloc")]
impl<'a> SoaSink<'a> {
    pub fn new(batch: &'a mut EventBatch) -> Self {
        let n = batch.t.len();
        debug_assert!(batch.x.len() == n && batch.y.len() == n && batch.p.len() == n, "EventBatch columns out of step");
        let mut s = Self { batch, n, cap: 0, px: core::ptr::null_mut(), py: core::ptr::null_mut(), pp: core::ptr::null_mut(), pt: core::ptr::null_mut() };
        s.refresh();
        s
    }

    /// Takes the columns' pointers and common capacity (after a reserve, which may move them).
    #[inline(always)]
    fn refresh(&mut self) {
        let b = &mut *self.batch;
        self.cap = b.x.capacity().min(b.y.capacity()).min(b.p.capacity()).min(b.t.capacity());
        (self.px, self.py, self.pp, self.pt) = (b.x.as_mut_ptr(), b.y.as_mut_ptr(), b.p.as_mut_ptr(), b.t.as_mut_ptr());
    }

    /// Every column's length becomes the rows written.
    #[inline(always)]
    fn commit(&mut self) {
        let (b, n) = (&mut *self.batch, self.n);
        // SAFETY: rows below n hold all four fields (each write path writes a row's fields before n passes it);
        // n <= cap <= every column's capacity.
        unsafe {
            b.x.set_len(n);
            b.y.set_len(n);
            b.p.set_len(n);
            b.t.set_len(n);
        }
    }

    /// Room for `k` more rows: reserves at least half the length and at least 4096 rows, column by column, and takes
    /// the pointers after any outcome, so a reservation that fails after earlier columns moved leaves no pointer to
    /// their old storage; then panics with the failure.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, k: usize) {
        let n = k.max(self.n / 2).max(4096);
        // No huge pages here: a sink that grows by itself grows again, and moving huge pages copies them; a hint
        // (`reserve_events`) or a reservation asks for them once, at its size.
        let b = &mut *self.batch;
        let r = b.x.try_reserve(n).and_then(|_| b.y.try_reserve(n)).and_then(|_| b.t.try_reserve(n)).and_then(|_| b.p.try_reserve(n));
        self.refresh();
        if let Err(e) = r {
            panic!("SoaSink: room for {n} more rows: {e}");
        }
    }
}

#[cfg(feature = "alloc")]
impl SpareRows for SoaSink<'_> {
    /// # Safety
    /// As the trait states: only the spare of [`SoaSink::cd_spare`] calls it, with the rows it wrote.
    #[inline(always)]
    unsafe fn rows_pushed(&mut self, k: usize) {
        self.n += k;
        self.commit();
    }
}

#[cfg(feature = "alloc")]
impl Sink for SoaSink<'_> {
    fn places_marks_back(&self) -> bool {
        true
    }
    fn mark_back(&mut self, back: usize, mark: unievent_core::sink::RowMark) {
        use unievent_core::sink::RowMark;
        let mark = match mark {
            RowMark::Trigger { t, id, value } => Mark::Trigger { t, id, value },
            RowMark::Others { t, subtype, payload } => Mark::Others { t, subtype, payload },
        };
        self.batch.mark_back(back, mark);
    }
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        if self.cap - self.n < 32 {
            self.grow(32);
        }
        let n = self.n;
        // Sparse words (up to 4 events, the common case in real scenes) take a bit-scan loop that counts what it writes
        // (no popcount: a long sequence on the baseline x86-64 ISA) and four fixed stores of y, p, t; dense words (test
        // pattern, bursts) expand the mask a byte at a time through a 256-entry table of bit positions and fill all 32
        // slots of y, p, t with fixed-length stores the compiler vectorizes. Slots past k are scratch.
        // SAFETY (every write below): n + 32 <= cap, so rows n..n + 32 of every column lie in its spare capacity
        // behind the cached pointers; only rows below n + k are committed, and those are all written.
        let mut k = 0;
        unsafe {
            let (px, py, pp, pt) = (self.px.add(n), self.py.add(n), self.pp.add(n), self.pt.add(n));
            let mut m = mask;
            while m != 0 && k < 4 {
                px.add(k).write(x0.wrapping_add(m.trailing_zeros() as u16));
                m &= m - 1;
                k += 1;
            }
            if m == 0 {
                for j in 0..4 {
                    py.add(j).write(y);
                    pp.add(j).write(p);
                    pt.add(j).write(t);
                }
            } else {
                k = mask.count_ones() as usize;
                #[cfg(target_arch = "aarch64")]
                dense_fill_neon(px, py, pp, pt, x0, y, p, t, mask);
                #[cfg(not(target_arch = "aarch64"))]
                {
                    // j <= 8 * byte, so each 8-lane store ends at or before slot 32
                    let mut j = 0;
                    for byte in 0..4u16 {
                        let m = (mask >> (8 * byte)) as u8;
                        let base = x0.wrapping_add(8 * byte);
                        let pos = &BIT_POS[m as usize];
                        for (i, &b) in pos.iter().enumerate() {
                            px.add(j + i).write(base.wrapping_add(b as u16));
                        }
                        j += m.count_ones() as usize;
                    }
                    for j in 0..32 {
                        py.add(j).write(y);
                        pp.add(j).write(p);
                        pt.add(j).write(t);
                    }
                }
            }
        }
        self.n = n + k;
        self.commit();
    }
    /// One capacity check and four stores.
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        if self.n == self.cap {
            self.grow(1);
        }
        let n = self.n;
        // SAFETY: n < cap: row n lies in every column's spare capacity.
        unsafe {
            self.px.add(n).write(x);
            self.py.add(n).write(y);
            self.pp.add(n).write(p);
            self.pt.add(n).write(t);
        }
        self.n = n + 1;
        self.commit();
    }
    /// One reserve and four copies.
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        unievent_core::sink::same_len(xs, ys, ps, ts);
        let k = ts.len();
        if self.cap - self.n < k {
            self.grow(k);
        }
        let n = self.n;
        // SAFETY: n + k <= cap; the sources are shared borrows, so they cannot overlap the spare capacity of a batch
        // this sink borrows exclusively.
        unsafe {
            core::ptr::copy_nonoverlapping(xs.as_ptr(), self.px.add(n), k);
            core::ptr::copy_nonoverlapping(ys.as_ptr(), self.py.add(n), k);
            core::ptr::copy_nonoverlapping(ps.as_ptr(), self.pp.add(n), k);
            core::ptr::copy_nonoverlapping(ts.as_ptr(), self.pt.add(n), k);
        }
        self.n = n + k;
        self.commit();
    }
    /// Reserves room for `n` more rows in one step when it can get it (`try_reserve_exact`); a hint it cannot meet
    /// changes nothing. Columns that ask for huge pages take half again as much room (the internal huge-page allocator): moving huge
    /// pages to grow copies them, and room never written costs no memory.
    fn reserve_events(&mut self, n: usize) {
        if self.cap - self.n >= n {
            return;
        }
        let n = if crate::huge::roomy(n.saturating_mul(13)) { n.saturating_add(n / 2) } else { n };
        let b = &mut *self.batch;
        let before = b.caps();
        let _ = b.x.try_reserve_exact(n).and_then(|_| b.y.try_reserve_exact(n)).and_then(|_| b.p.try_reserve_exact(n)).and_then(|_| b.t.try_reserve_exact(n));
        b.advise_grown(before);
        self.refresh();
    }
    /// Rows `n..n + k` of the columns, written in place; the rows pushed are committed when the spare is dropped.
    #[inline(always)]
    fn cd_spare(&mut self, k: usize) -> Option<CdSpare<'_>> {
        if self.cap - self.n < k {
            self.grow(k);
        }
        let n = self.n;
        let (px, py, pp, pt) = (self.px, self.py, self.pp, self.pt);
        // SAFETY: n + k <= cap, so rows n..n + k of every column are spare capacity behind the cached pointers, and no
        // one else writes them while the spare borrows the sink; `push` writes a row's four fields before the row
        // counts, so `rows_pushed` commits only written rows.
        Some(unsafe { CdSpare::new(px.add(n), py.add(n), pp.add(n), pt.add(n), k, self) })
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        self.batch.mark(Mark::Trigger { t, id, value });
    }
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32) {
        self.batch.mark(Mark::Others { t, subtype, payload });
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: Timestamp) {
        self.batch.mark(Mark::Epoch { t, epoch });
    }
    /// The batch is the destination: nothing is held back.
    #[inline(always)]
    fn flush(&mut self) {}
    /// Its flush does nothing: the batch holds every event the sink took, at any point.
    #[inline(always)]
    fn coalesces_flushes(&self) -> bool {
        true
    }
}


#[cfg(all(test, feature = "alloc"))]
mod whole_hint_tests {
    use super::*;

    fn rows_with_spare_capacity() -> EventBatch {
        let mut b = EventBatch::with_capacity(Geometry::new(64, 64), 8);
        b.push(1, 2, 0, 100);
        b.push(3, 4, 1, 101);
        b
    }

    #[test]
    fn whole_hint_exact_reservation_preserves_rows_and_adequate_capacity() {
        let mut b = rows_with_spare_capacity();
        let rows = b.clone();
        let before = b.caps();
        b.try_reserve_exact(4).unwrap();
        assert_eq!(b.caps(), before);
        assert_eq!(b, rows);
        b.try_reserve_exact(32).unwrap();
        assert!(b.caps().iter().all(|&cap| cap >= b.len() + 32));
        assert_eq!(b, rows);
    }

    #[test]
    fn whole_hint_capacity_overflow_is_an_error_without_changing_rows() {
        let mut b = rows_with_spare_capacity();
        let rows = b.clone();
        let before = b.caps();
        assert!(b.try_reserve_exact(usize::MAX).is_err());
        assert_eq!(b.caps(), before);
        assert_eq!(b, rows);
    }
}
