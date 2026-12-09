//! XDC1, the archive's exact payload coding (B3a_ARCHIVE_FORMAT.md section 3): lossless on any byte string. Each
//! 64-bit word falls in one of three classes (CD, TIME_HIGH, raw); CD and TIME_HIGH words are split into byte
//! columns with y and TIME_HIGH deltas, and every other word is kept verbatim in the raw column. A body decodes alone:
//! predictors start at 0 in every body, so no state crosses packets or chunks. Bytes before the first whole word
//! (`lead`) and after the last (the partial tail) are stored verbatim.
//!
//! Columns, deltas and the single-bit mask form follow the earlier prototype codec, with its dropped tail and chunk-coupled reset removed.

use std::alloc::{alloc, dealloc, Layout};
use std::borrow::Cow;
use std::cell::Cell;
use std::ffi::c_void;
use std::fmt;
use std::mem::MaybeUninit;
use zstd_sys as zs;

const NCOL: usize = 8;
const HEAD: usize = 72;
const TAG_TIME_HIGH: u8 = 0x80;
const TAG_RAW: u8 = 0xFF;
const TH_MASK: u32 = 0x0FFF_FFFF;
const XDC2: u8 = 2;

thread_local! { static SUPPORTED: Cell<u8> = const { Cell::new(XDC2) }; }

pub fn supported_version() -> u8 {
    SUPPORTED.with(Cell::get)
}

#[doc(hidden)]
pub fn set_supported_version(v: u8) -> u8 {
    SUPPORTED.with(|s| s.replace(v.clamp(1, XDC2)))
}

/// Why a body is not XDC1: every one is a record defect to the archive reader, except [`Error::Budget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The body is shorter than its header or its lengths do not add up to it.
    Length,
    /// A reserved byte is not zero, or `lead` is above 7 or the payload.
    Header,
    /// A column's zstd frame did not decode to its stated length, or a stored column's two lengths differ.
    Column,
    /// A tag from 0x81 to 0xFE, or `n_words` unequal to the tag count.
    Tag,
    /// A column read past its end, or a column byte left unused.
    ColumnUse,
    /// A decoded x or y above 0x7FF, or a TIME_HIGH delta at or above 2^28.
    Range,
    Version { found: u8, supported: u8 },
    /// Not a defect of the input: the payload is above the caller's per-record limit, or a buffer or a zstd decoder
    /// allocation did not fit in what the [`Workspace`] had left.
    Budget,
}

/// What one read may allocate, set by the caller. Retained data (the records a read returns) and temporary
/// workspace (a chunk's records, XDC1 columns, zstd decoder contexts and windows) are budgeted apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeBudget {
    /// The most bytes one returned record may hold: a packet's wire bytes, a refused frame, a JSON record's parsed
    /// tree, a metadata map.
    pub per_record: u64,
    /// The most temporary bytes held at once while one record or chunk decodes, zstd's own allocations included.
    pub workspace: u64,
    /// The most bytes one read may retain in total: every returned record with its per-record bookkeeping, the
    /// channel table, and strict's copies of the data section, summed.
    pub aggregate: u64,
}

impl DecodeBudget {
    /// 64 MiB per record (16 times the writer's 4 MiB chunk); 256 MiB of workspace, which holds a chunk of one such
    /// record, its XDC1 columns (at most 9/8 of its payload) and the decoder contexts; no aggregate limit, so no valid
    /// recording is refused for its length, and what a read retains grows with what it returns: a small compressed
    /// file can expand to any size. For files from outside, use [`DecodeBudget::bounded`].
    pub const DEFAULT: DecodeBudget = DecodeBudget { per_record: 64 << 20, workspace: 256 << 20, aggregate: u64::MAX };

    /// The policy for files from outside: [`DecodeBudget::DEFAULT`]'s per-record and workspace limits, and at most
    /// `retained` bytes kept by the whole read, so a compressed file cannot expand past what the caller can hold. A
    /// recording that needs more is refused ([`Error::Budget`] at the decoder, the reader's budget error), never cut.
    pub const fn bounded(retained: u64) -> DecodeBudget {
        DecodeBudget { aggregate: retained, ..DecodeBudget::DEFAULT }
    }
}

impl Default for DecodeBudget {
    fn default() -> Self {
        DecodeBudget::DEFAULT
    }
}

/// Temporary bytes held at once, against a limit: the buffers callers [`take`](Workspace::take), and every
/// allocation of a zstd decoder this crate creates, which goes through this meter by zstd's custom-allocator API.
/// One decoder is created lazily and reused across bodies and chunk reads until the workspace is dropped.
#[derive(Debug)]
pub struct Workspace {
    // The context's opaque allocator pointer stays valid when a Workspace moves.
    meter: Box<Meter>,
    decoder: Cell<*mut zs::ZSTD_DCtx>,
}

#[derive(Debug)]
struct Meter {
    limit: u64,
    held: Cell<u64>,
    peak: Cell<u64>,
    refusals: Cell<u64>,
    last_refused: Cell<u64>,
}

/// Bytes taken from a [`Workspace`], given back when dropped.
#[derive(Debug)]
pub struct Held<'w> {
    ws: &'w Workspace,
    n: u64,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.ws.give(self.n);
    }
}

impl Workspace {
    pub fn new(limit: u64) -> Self {
        Workspace {
            meter: Box::new(Meter { limit, held: Cell::new(0), peak: Cell::new(0), refusals: Cell::new(0), last_refused: Cell::new(0) }),
            decoder: Cell::new(std::ptr::null_mut()),
        }
    }

    /// The most bytes held at once so far.
    pub fn peak(&self) -> u64 {
        self.meter.peak.get()
    }

    /// The size of the last request that did not fit since the previous call, 0 if none: a later failure that no
    /// refusal caused never reports an earlier one.
    pub fn take_refused(&self) -> u64 {
        self.meter.take_refused()
    }

    fn grab(&self, n: u64) -> bool {
        self.meter.grab(n)
    }

    fn give(&self, n: u64) {
        self.meter.give(n);
    }

    /// Takes `n` bytes until the result drops, or [`Error::Budget`] when they do not fit.
    pub fn take(&self, n: u64) -> Result<Held<'_>, Error> {
        if self.grab(n) { Ok(Held { ws: self, n }) } else { Err(Error::Budget) }
    }
}

// SAFETY: a workspace exclusively owns its decoder and boxed meter. Moving both to another thread is safe;
// the Cells in Meter keep Workspace !Sync, so no decoder can be used concurrently.
unsafe impl Send for Workspace {}

impl Drop for Workspace {
    fn drop(&mut self) {
        // SAFETY: no borrowed DCtx or Held can survive this Workspace. The boxed meter remains live throughout
        // ZSTD_freeDCtx, including every custom allocator callback.
        unsafe { zs::ZSTD_freeDCtx(self.decoder.get()) };
    }
}

impl Meter {
    fn take_refused(&self) -> u64 {
        self.last_refused.replace(0)
    }

    fn grab(&self, n: u64) -> bool {
        match self.held.get().checked_add(n).filter(|&h| h <= self.limit) {
            Some(h) => {
                self.held.set(h);
                self.peak.set(self.peak.get().max(h));
                true
            }
            None => {
                self.refusals.set(self.refusals.get() + 1);
                self.last_refused.set(n);
                false
            }
        }
    }

    fn give(&self, n: u64) {
        self.held.set(self.held.get().saturating_sub(n));
    }
}

const ALIGN: usize = 16;

/// zstd's allocation, through the workspace `opaque` points to: refused with a null (which zstd reports as an
/// error) when it does not fit. The block's size is kept in front of it for [`ws_free`].
unsafe extern "C" fn ws_alloc(opaque: *mut c_void, size: usize) -> *mut c_void {
    let ws = unsafe { &*(opaque as *const Meter) };
    let Some(total) = size.checked_add(ALIGN) else { return std::ptr::null_mut() };
    let Ok(layout) = Layout::from_size_align(total, ALIGN) else { return std::ptr::null_mut() };
    if !ws.grab(total as u64) {
        return std::ptr::null_mut();
    }
    let p = unsafe { alloc(layout) };
    if p.is_null() {
        ws.give(total as u64);
        return std::ptr::null_mut();
    }
    unsafe {
        (p as *mut usize).write(total);
        p.add(ALIGN) as *mut c_void
    }
}

unsafe extern "C" fn ws_free(opaque: *mut c_void, address: *mut c_void) {
    if address.is_null() {
        return;
    }
    let ws = unsafe { &*(opaque as *const Meter) };
    unsafe {
        let p = (address as *mut u8).sub(ALIGN);
        let total = (p as *const usize).read();
        dealloc(p, Layout::from_size_align_unchecked(total, ALIGN));
        ws.give(total as u64);
    }
}

/// A borrowed handle to the workspace's reusable decoder; the workspace frees it with its meter still live.
struct DCtx<'w> {
    p: *mut zs::ZSTD_DCtx,
    ws: &'w Workspace,
}

impl<'w> DCtx<'w> {
    fn new(ws: &'w Workspace) -> Result<Self, Error> {
        let before = ws.meter.refusals.get();
        let cached = ws.decoder.get();
        if !cached.is_null() {
            let d = DCtx { p: cached, ws };
            // A truncated salvage stream may leave the context mid-frame. Reset its session before reuse,
            // keeping allocations and the checked window limit.
            let r = unsafe { zs::ZSTD_DCtx_reset(cached, zs::ZSTD_ResetDirective::ZSTD_reset_session_only) };
            return if is_error(r) { Err(d.error(before)) } else { Ok(d) };
        }
        let mem = zs::ZSTD_customMem {
            customAlloc: Some(ws_alloc), customFree: Some(ws_free), opaque: &*ws.meter as *const Meter as *mut c_void,
        };
        // SAFETY: the boxed meter's address is stable; Workspace frees the context before dropping the meter.
        let p = unsafe { zs::ZSTD_createDCtx_advanced(mem) };
        if p.is_null() {
            return Err(if ws.meter.refusals.get() > before { Error::Budget } else { Error::Column });
        }
        // The meter, not zstd's default 128 MiB window limit, decides what a frame may hold. zstd's largest
        // supported log is 30 on 32-bit and 31 on 64-bit; never assume the latter or ignore a rejected setting.
        let bounds = unsafe { zs::ZSTD_dParam_getBounds(zs::ZSTD_dParameter::ZSTD_d_windowLogMax) };
        if is_error(bounds.error) || set_window_log_max(p, bounds.upperBound).is_err() {
            unsafe { zs::ZSTD_freeDCtx(p) };
            return Err(Error::Column);
        }
        ws.decoder.set(p);
        Ok(DCtx { p, ws })
    }

    /// A failed zstd call as an [`Error`]: [`Error::Budget`] when the meter refused an allocation since `before`.
    fn error(&self, before: u64) -> Error {
        if self.ws.meter.refusals.get() > before { Error::Budget } else { Error::Column }
    }
}

fn set_window_log_max(p: *mut zs::ZSTD_DCtx, value: i32) -> Result<(), Error> {
    let r = unsafe { zs::ZSTD_DCtx_setParameter(p, zs::ZSTD_dParameter::ZSTD_d_windowLogMax, value) };
    if is_error(r) { Err(Error::Column) } else { Ok(()) }
}

fn is_error(code: usize) -> bool {
    unsafe { zs::ZSTD_isError(code) != 0 }
}

/// Whether `b` starts with a zstd frame or a skippable frame: never a legacy frame, whose decoder would allocate
/// outside the meter.
fn standard_frame(b: &[u8]) -> bool {
    let Some(m) = b.get(..4).map(|m| u32::from_le_bytes([m[0], m[1], m[2], m[3]])) else { return false };
    m == zs::ZSTD_MAGICNUMBER || m & zs::ZSTD_MAGIC_SKIPPABLE_MASK == zs::ZSTD_MAGIC_SKIPPABLE_START
}

/// Whether `b` is whole frames, each standard.
fn standard_frames(mut b: &[u8]) -> bool {
    while !b.is_empty() {
        if !standard_frame(b) {
            return false;
        }
        let n = unsafe { zs::ZSTD_findFrameCompressedSize(b.as_ptr() as *const c_void, b.len()) };
        if is_error(n) || n == 0 || n > b.len() {
            return false;
        }
        b = &b[n..];
    }
    true
}

/// The window a zstd frame asks its decoder to hold, from its header (RFC 8878 section 3.1.1.1); `None` when no
/// frame header parses there.
pub fn zstd_window(frame: &[u8]) -> Option<u64> {
    if frame.get(..4)? != [0x28, 0xB5, 0x2F, 0xFD] {
        return None;
    }
    let fhd = *frame.get(4)?;
    let (fcs, single, dict) = (fhd >> 6, fhd & 0x20 != 0, fhd & 3);
    if !single {
        let wd = *frame.get(5)?;
        let base = 1u64 << (10 + (wd >> 3));
        return Some(base + base / 8 * (wd & 7) as u64);
    }
    // a single-segment frame's window is its content size
    let at = 5 + [0, 1, 2, 4][dict as usize];
    let n = [1, 2, 4, 8][fcs as usize];
    let b = frame.get(at..at + n)?;
    let v = b.iter().rev().fold(0u64, |v, &x| v << 8 | x as u64);
    Some(if n == 2 { v + 256 } else { v })
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Version { found, supported } => write!(f, "unsupported archive version {found} (this reader supports up to {supported})"),
            _ => write!(f, "XDC1 {self:?} defect"),
        }
    }
}

impl std::error::Error for Error {}

/// Payload bytes before the first whole word of the source, given the source offset of the payload's first byte:
/// after a source that cut a word, realigning keeps the words in their columns. Ratio only, never exactness.
pub fn lead(source_offset: Option<u64>, payload_len: usize) -> usize {
    source_offset.map_or(0, |o| ((8 - o % 8) % 8) as usize).min(payload_len)
}

/// Encodes `payload` as an XDC1 body: column frames compressed with zstd at `level` (codec 1), or stored (codec 3).
pub fn encode(payload: &[u8], lead: usize, stored: bool, level: i32) -> Vec<u8> {
    let lead = lead.min(7).min(payload.len());
    let words = &payload[lead..lead + (payload.len() - lead) / 8 * 8];
    let mut cols: [Vec<u8>; NCOL] = Default::default();
    let (mut ypred, mut thpred) = (0u16, 0u32);
    {
        let [tag, xl, xh, yl, yh, mk, th, raw] = &mut cols;
        for c in words.chunks_exact(8) {
            let w = u64::from_le_bytes(c.try_into().unwrap());
            let ty = w >> 60;
            if ty <= 1 {
                tag.push((ty << 6 | (w >> 54) & 63) as u8);
                let x0 = ((w >> 43) & 0x7FF) as u16;
                let mask = w as u32;
                let xv = if mask.count_ones() == 1 && x0 % 32 == 0 {
                    x0 + mask.trailing_zeros() as u16
                } else {
                    mk.extend_from_slice(&mask.to_le_bytes());
                    x0 | 0x8000
                };
                xl.push(xv as u8);
                xh.push((xv >> 8) as u8);
                let y = ((w >> 32) & 0x7FF) as u16;
                let dy = y.wrapping_sub(ypred);
                ypred = y;
                yl.push(dy as u8);
                yh.push((dy >> 8) as u8);
            } else if ty == 8 && w as u32 == 0 {
                let t = ((w >> 32) as u32) & TH_MASK;
                tag.push(TAG_TIME_HIGH);
                th.extend_from_slice(&(t.wrapping_sub(thpred) & TH_MASK).to_le_bytes());
                thpred = t;
            } else {
                tag.push(TAG_RAW);
                raw.extend_from_slice(c);
            }
        }
    }
    columns_body(payload, lead, words.len(), &cols, stored, level)
}

/// Encodes `payload` as an XDC2 body: XDC1's columns and header with byte 1 set to 2, and three predictors more
/// in the CD words, each starting at 0 in every body: the time-low bits in the tag are the difference from the
/// previous CD word's (modulo 64), and x and y are zig-zagged differences from the previous CD word's (modulo 2^11),
/// x meaning the event's own column for a single-bit word and the word's base column otherwise.
pub fn encode2(payload: &[u8], lead: usize, stored: bool, level: i32) -> Vec<u8> {
    let lead = lead.min(7).min(payload.len());
    let words = &payload[lead..lead + (payload.len() - lead) / 8 * 8];
    let mut cols: [Vec<u8>; NCOL] = Default::default();
    let (mut tpred, mut xpred, mut ypred, mut thpred) = (0u64, 0u16, 0u16, 0u32);
    {
        let [tag, xl, xh, yl, yh, mk, th, raw] = &mut cols;
        for c in words.chunks_exact(8) {
            let w = u64::from_le_bytes(c.try_into().unwrap());
            let ty = w >> 60;
            if ty <= 1 {
                let tl = (w >> 54) & 63;
                tag.push((ty << 6 | tl.wrapping_sub(tpred) & 63) as u8);
                tpred = tl;
                let x0 = ((w >> 43) & 0x7FF) as u16;
                let mask = w as u32;
                let (x, flag) = if mask.count_ones() == 1 && x0 % 32 == 0 {
                    (x0 + mask.trailing_zeros() as u16, 0)
                } else {
                    mk.extend_from_slice(&mask.to_le_bytes());
                    (x0, 0x8000)
                };
                let xv = zigzag11(x.wrapping_sub(xpred)) | flag;
                xpred = x;
                xl.push(xv as u8);
                xh.push((xv >> 8) as u8);
                let y = ((w >> 32) & 0x7FF) as u16;
                let dy = zigzag11(y.wrapping_sub(ypred));
                ypred = y;
                yl.push(dy as u8);
                yh.push((dy >> 8) as u8);
            } else if ty == 8 && w as u32 == 0 {
                let t = ((w >> 32) as u32) & TH_MASK;
                tag.push(TAG_TIME_HIGH);
                th.extend_from_slice(&(t.wrapping_sub(thpred) & TH_MASK).to_le_bytes());
                thpred = t;
            } else {
                tag.push(TAG_RAW);
                raw.extend_from_slice(c);
            }
        }
    }
    let mut out = columns_body(payload, lead, words.len(), &cols, stored, level);
    out[1] = XDC2;
    out
}

/// An 11-bit difference as a zig-zag number: 0, -1, 1, -2, ... become 0, 1, 2, 3, ...
fn zigzag11(d: u16) -> u16 {
    let s = ((d << 5) as i16) >> 5;
    ((s << 1) ^ (s >> 15)) as u16 & 0x7FF
}

fn unzigzag11(z: u16) -> u16 {
    (z >> 1) ^ (z & 1).wrapping_neg()
}

fn columns_body(payload: &[u8], lead: usize, words: usize, cols: &[Vec<u8>; NCOL], stored: bool, level: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEAD + payload.len());
    out.extend_from_slice(&[lead as u8, 0, 0, 0]);
    out.extend_from_slice(&((words / 8) as u32).to_le_bytes());
    let frames: Vec<Vec<u8>> = cols
        .iter()
        .map(|c| match (c.is_empty(), stored) {
            (true, _) => Vec::new(),
            (false, true) => c.clone(),
            (false, false) => zstd::bulk::compress(c, level).expect("zstd compresses any input"),
        })
        .collect();
    for (c, f) in cols.iter().zip(&frames) {
        out.extend_from_slice(&(c.len() as u32).to_le_bytes());
        out.extend_from_slice(&(f.len() as u32).to_le_bytes());
    }
    out.extend_from_slice(&payload[..lead]);
    frames.iter().for_each(|f| out.extend_from_slice(f));
    out.extend_from_slice(&payload[lead + words..]);
    out
}

fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize
}

/// The most bytes zstd can expand one input byte to: an RLE block is 3 header bytes and 1 byte for 128 KiB.
pub const ZSTD_MAX_RATIO: u64 = 1 << 15;

/// Decodes zstd `frame`, which must hold exactly `len` bytes, within [`DecodeBudget::DEFAULT`].
pub fn unzstd(frame: &[u8], len: usize, one_frame: bool) -> Option<Vec<u8>> {
    unzstd_within(frame, len, one_frame, DecodeBudget::DEFAULT.per_record).ok()
}

/// Decodes zstd `frame`, which must hold exactly `len` bytes, at most `limit` ([`Error::Budget`] above it), its
/// decoder within [`DecodeBudget::DEFAULT`]'s workspace.
pub fn unzstd_within(frame: &[u8], len: usize, one_frame: bool, limit: u64) -> Result<Vec<u8>, Error> {
    if len as u64 > limit {
        return Err(Error::Budget);
    }
    let ws = Workspace::new(DecodeBudget::DEFAULT.workspace);
    let mut out = Vec::new();
    unzstd_into(frame, len, one_frame, &ws, &mut out)?;
    Ok(out)
}

/// Decodes zstd `frame`, which must hold exactly `len` bytes, appending them to `out`, which the caller has charged.
/// `len` comes from untrusted lengths, so it is checked against what `frame` can expand to before `out` grows. With
/// `one_frame`, `frame` must be one zstd frame ending at its end; otherwise whole frames. A legacy frame is refused
/// (its decoder allocates outside the meter), and every allocation of the decoder goes through `ws`. A failure is
/// [`Error::Column`], or [`Error::Budget`] when `ws` refused an allocation.
pub fn unzstd_into(frame: &[u8], len: usize, one_frame: bool, ws: &Workspace, out: &mut Vec<u8>) -> Result<(), Error> {
    let d = DCtx::new(ws)?;
    unzstd_with(&d, frame, len, one_frame, out)
}

fn unzstd_with(d: &DCtx, frame: &[u8], len: usize, one_frame: bool, out: &mut Vec<u8>) -> Result<(), Error> {
    if len as u64 > (frame.len() as u64).saturating_mul(ZSTD_MAX_RATIO) || !standard_frames(frame) {
        return Err(Error::Column);
    }
    if one_frame && unsafe { zs::ZSTD_findFrameCompressedSize(frame.as_ptr() as *const c_void, frame.len()) } != frame.len() {
        return Err(Error::Column);
    }
    out.try_reserve_exact(len).map_err(|_| Error::Budget)?;
    let (at, before) = (out.len(), d.ws.meter.refusals.get());
    // SAFETY: `out` has `len` bytes of spare capacity, and zstd writes at most `len` bytes there.
    let n = unsafe { zs::ZSTD_decompressDCtx(d.p, out.as_mut_ptr().add(at) as *mut c_void, len, frame.as_ptr() as *const c_void, frame.len()) };
    if is_error(n) {
        return Err(d.error(before));
    }
    if n != len {
        return Err(Error::Column);
    }
    unsafe { out.set_len(at + n) };
    Ok(())
}

/// What a cut or damaged run of zstd frames decodes to as a stream, appended to `out`: frame by frame up to the first
/// error or the first frame that is not standard, at most `size` bytes (a stated size no CRC covers). `out` grows
/// only within `held`, taken from `ws`, and the decoder's window and buffers come from `ws` too: a stream that needs
/// more is [`Error::Budget`].
pub fn unzstd_prefix<'w>(frames: &[u8], size: usize, ws: &'w Workspace, held: &mut Held<'w>, out: &mut Vec<u8>) -> Result<(), Error> {
    const BUF: usize = 1 << 16;
    if !standard_frame(frames) {
        return Ok(());
    }
    if let Some(w) = zstd_window(frames) {
        drop(ws.take(w)?);
    }
    let d = DCtx::new(ws)?;
    let _scratch = ws.take(BUF as u64)?;
    let mut buf = Vec::<u8>::new();
    buf.try_reserve_exact(BUF).map_err(|_| Error::Budget)?;
    let mut inb = zs::ZSTD_inBuffer { src: frames.as_ptr() as *const c_void, size: frames.len(), pos: 0 };
    let start = out.len();
    while out.len() - start < size {
        let mut ob = zs::ZSTD_outBuffer { dst: buf.as_mut_ptr() as *mut c_void, size: BUF, pos: 0 };
        let (before, pos) = (ws.meter.refusals.get(), inb.pos);
        // SAFETY: both buffers point at live memory of the sizes given.
        let r = unsafe { zs::ZSTD_decompressStream(d.p, &mut ob, &mut inb) };
        if is_error(r) {
            return match d.error(before) {
                Error::Budget => Err(Error::Budget),
                _ => Ok(()),
            };
        }
        let k = ob.pos.min(size - (out.len() - start));
        if out.len() + k > out.capacity() {
            let want = out.capacity().saturating_mul(2).max(out.len() + k).min(start + size);
            held.grow((want - out.capacity()) as u64)?;
            out.try_reserve_exact(want - out.len()).map_err(|_| Error::Budget)?;
        }
        // SAFETY: zstd initialized ob.pos bytes of this spare-capacity buffer, and k <= ob.pos <= BUF.
        let produced = unsafe { std::slice::from_raw_parts(buf.as_ptr(), k) };
        out.extend_from_slice(produced);
        let rest = &frames[inb.pos..];
        if (r == 0 && (rest.is_empty() || !standard_frame(rest))) || (ob.pos == 0 && inb.pos == pos) {
            break;
        }
    }
    Ok(())
}

impl Held<'_> {
    /// Takes `n` more bytes for this hold.
    pub fn grow(&mut self, n: u64) -> Result<(), Error> {
        if self.ws.grab(n) {
            self.n += n;
            Ok(())
        } else {
            Err(Error::Budget)
        }
    }
}

/// Decodes an XDC1 body back to the `payload_len` bytes it holds (codec 3 when `stored`), refusing every defect the
/// XDC1 format reference lists, within [`DecodeBudget::DEFAULT`].
pub fn decode(body: &[u8], payload_len: usize, stored: bool) -> Result<Vec<u8>, Error> {
    decode_within(body, payload_len, stored, DecodeBudget::DEFAULT.per_record)
}

/// [`decode`] with a payload of at most `limit` bytes ([`Error::Budget`] above it), its columns and decoders within
/// [`DecodeBudget::DEFAULT`]'s workspace.
pub fn decode_within(body: &[u8], payload_len: usize, stored: bool, limit: u64) -> Result<Vec<u8>, Error> {
    if payload_len as u64 > limit {
        return Err(Error::Budget);
    }
    let ws = Workspace::new(DecodeBudget::DEFAULT.workspace);
    let mut out = Vec::new();
    decode_into(body, payload_len, stored, &ws, &mut out)?;
    Ok(out)
}

/// [`decode`], appending the payload to `out`, which the caller has charged. The compressed columns (their stated
/// lengths, checked against the word count first) and their decoder are taken from `ws` before anything is
/// allocated; stored columns are read in place.
pub fn decode_into(body: &[u8], payload_len: usize, stored: bool, ws: &Workspace, out: &mut Vec<u8>) -> Result<(), Error> {
    if body.len() < HEAD {
        return Err(Error::Length);
    }
    let (lead, n_words, v2) = (body[0] as usize, u32_at(body, 4), body[1] == XDC2);
    let (found, supported) = (body[1].max(1), supported_version());
    if body[1] != 1 && found > supported {
        return Err(Error::Version { found, supported });
    }
    if !matches!(body[1], 0 | XDC2) || body[2..4] != [0, 0] || lead > 7 || lead > payload_len {
        return Err(Error::Header);
    }
    let tail = payload_len.checked_sub(lead).and_then(|r| r.checked_sub(n_words.checked_mul(8)?)).ok_or(Error::Length)?;
    if tail > 7 {
        return Err(Error::Length);
    }
    let lens: Vec<(usize, usize)> = (0..NCOL).map(|i| (u32_at(body, 8 + 8 * i), u32_at(body, 12 + 8 * i))).collect();
    let columns: u64 = lens.iter().map(|l| l.1 as u64).sum();
    if (HEAD + lead + tail) as u64 + columns != body.len() as u64 {
        return Err(Error::Length);
    }
    // Column budgets from the word count, checked before any column is decoded: one tag per word; the CD byte
    // columns at most one byte per word; masks and TIME_HIGH deltas 4 bytes, raw words 8 bytes, per word at most.
    let n = n_words as u64;
    let budget = [(n, 1), (n, 1), (n, 1), (n, 1), (n, 1), (4 * n, 4), (4 * n, 4), (8 * n, 8)];
    if lens[0].0 != n_words || lens.iter().zip(budget).any(|(&(raw, _), (most, unit))| raw as u64 > most || raw as u64 % unit != 0) {
        return Err(Error::Length);
    }
    let decoded: u64 = if stored { 0 } else { lens.iter().map(|l| l.0 as u64).sum() };
    let _columns = ws.take(decoded)?;
    let d = if stored || decoded == 0 { None } else { Some(DCtx::new(ws)?) };
    let mut at = HEAD + lead;
    let mut cols: Vec<Cow<[u8]>> = Vec::with_capacity(NCOL);
    for &(raw, comp) in &lens {
        let frame = &body[at..at + comp];
        at += comp;
        let col = match (raw, comp, &d) {
            (0, 0, _) => Cow::Borrowed(&[][..]),
            _ if stored && raw == comp => Cow::Borrowed(frame),
            (_, 0, _) | (0, _, _) => return Err(Error::Column),
            (_, _, Some(d)) => {
                let mut v = Vec::new();
                unzstd_with(d, frame, raw, true, &mut v)?;
                Cow::Owned(v)
            }
            (_, _, None) => return Err(Error::Column),
        };
        if col.len() != raw {
            return Err(Error::Column);
        }
        cols.push(col);
    }
    let [tag, xl, xh, yl, yh, mk, th, raw] = <[Cow<[u8]>; NCOL]>::try_from(cols).map_err(|_| Error::Length)?;
    if tag.len() != n_words {
        return Err(Error::Tag);
    }
    // Every column length is checked against the tags once, before the word loop: the loop then reads each
    // column through an iterator that cannot run out, and only the value checks stay per word.
    let (mut cds, mut ths, mut raws) = (0usize, 0usize, 0usize);
    for &tg in tag.iter() {
        match tg {
            0..=0x7F => cds += 1,
            TAG_TIME_HIGH => ths += 1,
            TAG_RAW => raws += 1,
            _ => return Err(cold(Error::Tag)),
        }
    }
    let masks = xh.get(..cds).map_or(0, |x| x.iter().filter(|&&b| b & 0x80 != 0).count());
    if [xl.len(), xh.len(), yl.len(), yh.len()] != [cds; 4] || mk.len() != 4 * masks || th.len() != 4 * ths || raw.len() != 8 * raws {
        return Err(cold(Error::ColumnUse));
    }
    out.try_reserve_exact(payload_len).map_err(|_| Error::Budget)?;
    let start = out.len();
    let words_end = lead + 8 * n_words;
    // Reconstruct into spare capacity without zeroing it. On a range error the caller's output is unchanged;
    // bytes become part of the Vec only after every word has been initialized successfully.
    let cols = [&tag[..], &xl, &xh, &yl, &yh, &mk, &th, &raw];
    let spare = &mut out.spare_capacity_mut()[lead..words_end];
    if v2 { words::<true>(cols, spare)? } else { words::<false>(cols, spare)? }
    out.extend_from_slice(&body[HEAD..HEAD + lead]);
    // SAFETY: reserve covered the entire payload; words initialized exactly 8 bytes per tag, and the lead was
    // just copied. No uninitialized bytes are exposed, including when words returns an error or panics.
    unsafe { out.set_len(start + words_end) };
    out.extend_from_slice(&body[body.len() - tail..]);
    debug_assert_eq!(out.len() - start, payload_len);
    Ok(())
}

/// The word loop over columns whose lengths match the tags (checked by the caller), writing `out`, 8 bytes a tag:
/// kept apart so its code does not depend on the checks around it.
#[inline(never)]
fn words<const V2: bool>(cols: [&[u8]; NCOL], out: &mut [MaybeUninit<u8>]) -> Result<(), Error> {
    let [tag, xl, xh, yl, yh, mk, th, raw] = cols;
    let mut cd = xl.iter().copied().zip(xh.iter().copied()).zip(yl.iter().copied().zip(yh.iter().copied()));
    let (mut mk, mut th, mut raw) = (mk.chunks_exact(4), th.chunks_exact(4), raw.chunks_exact(8));
    let le4 = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let (mut ypred, mut thpred, mut xpred, mut tpred) = (0u16, 0u32, 0u16, 0u64);
    for (&tg, w) in tag.iter().zip(out.chunks_exact_mut(8)) {
        let v = match tg {
            0..=0x7F if V2 => {
                let ((xl, xh), (yl, yh)) = cd.next().unwrap_or_default();
                let (xv, yv) = (u16::from_le_bytes([xl, xh]), u16::from_le_bytes([yl, yh]));
                if xv & 0x7800 != 0 || yv > 0x7FF {
                    return Err(cold(Error::Range));
                }
                let x = xpred.wrapping_add(unzigzag11(xv & 0x7FF)) & 0x7FF;
                let y = ypred.wrapping_add(unzigzag11(yv)) & 0x7FF;
                (xpred, ypred) = (x, y);
                tpred = (tpred + tg as u64) & 63;
                let (x0, mask) = if xv & 0x8000 != 0 { (x, mk.next().map_or(0, le4)) } else { (x & !31, 1u32 << (x & 31)) };
                (tg as u64 >> 6) << 60 | tpred << 54 | (x0 as u64) << 43 | (y as u64) << 32 | mask as u64
            }
            0..=0x7F => {
                let ((xl, xh), (yl, yh)) = cd.next().unwrap_or_default();
                let xv = u16::from_le_bytes([xl, xh]);
                let y = ypred.wrapping_add(u16::from_le_bytes([yl, yh]));
                ypred = y;
                let (x0, mask) = if xv & 0x8000 != 0 { (xv & 0x7FFF, mk.next().map_or(0, le4)) } else { (xv & !31, 1u32 << (xv & 31)) };
                if x0 > 0x7FF || y > 0x7FF {
                    return Err(cold(Error::Range));
                }
                (tg as u64 >> 6) << 60 | (tg as u64 & 63) << 54 | (x0 as u64) << 43 | (y as u64) << 32 | mask as u64
            }
            TAG_TIME_HIGH => {
                let d = th.next().map_or(0, le4);
                if d > TH_MASK {
                    return Err(cold(Error::Range));
                }
                thpred = thpred.wrapping_add(d) & TH_MASK;
                8u64 << 60 | (thpred as u64) << 32
            }
            _ => raw.next().map_or(0, |b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])),
        };
        // SAFETY: w is exactly 8 bytes of spare capacity; [u8; 8] has alignment 1. This initializes the whole word.
        unsafe { w.as_mut_ptr().cast::<[u8; 8]>().write(v.to_le_bytes()) };
    }
    Ok(())
}

/// The error of a rare path, kept out of the word loop.
#[cold]
#[inline(never)]
fn cold(e: Error) -> Error {
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_parameter_matches_native_bounds_and_checks_failure() {
        let ws = Workspace::new(2 << 20);
        let d = DCtx::new(&ws).unwrap();
        let bounds = unsafe { zs::ZSTD_dParam_getBounds(zs::ZSTD_dParameter::ZSTD_d_windowLogMax) };
        assert!(!is_error(bounds.error));
        let mut actual = 0;
        let r = unsafe { zs::ZSTD_DCtx_getParameter(d.p, zs::ZSTD_dParameter::ZSTD_d_windowLogMax, &mut actual) };
        assert!(!is_error(r) && actual == bounds.upperBound);
        // 30 is the native 32-bit bound and must be accepted even on a 64-bit build.
        assert_eq!(set_window_log_max(d.p, 30), Ok(()));
        assert_eq!(set_window_log_max(d.p, i32::MAX), Err(Error::Column));
    }

    #[test]
    fn decoder_and_meter_drop_together_after_moving_workspace() {
        let ws = Workspace::new(2 << 20);
        {
            let _d = DCtx::new(&ws).unwrap();
        }
        assert!(ws.meter.held.get() > 0);
        let ws = Box::new(ws);
        {
            let _d = DCtx::new(&ws).unwrap();
        }
        // Drop must refund the custom allocation before the meter itself goes away.
        let p = ws.decoder.replace(std::ptr::null_mut());
        unsafe { zs::ZSTD_freeDCtx(p) };
        assert_eq!(ws.meter.held.get(), 0);
    }

    #[test]
    fn every_class_round_trips() {
        let words: [u64; 6] = [
            0x8000_0040_0000_0000,
            0x1234_5678_9ABC_DEF0 & 0x1FFF_FFFF_FFFF_FFFF,
            (0x0F << 54) | (64 << 43) | (5 << 32) | 1 << 7,
            0x8000_0041_0000_0001,
            0xE000_0019_0000_0000,
            0,
        ];
        let mut p: Vec<u8> = vec![1, 2, 3];
        words.iter().for_each(|w| p.extend_from_slice(&w.to_le_bytes()));
        p.extend_from_slice(&[9, 8]);
        for stored in [false, true] {
            assert_eq!(decode(&encode(&p, 3, stored, 3), p.len(), stored), Ok(p.clone()));
        }
    }
}
