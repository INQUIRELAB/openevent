//! LZ4 block decoding through LZ4 1.10's C block decoder (the crate's own copy of `lz4.c`, compiled from source and
//! linked statically), written straight into a vector's spare capacity, with the vector's own last bytes as the
//! history a block may refer to; the decoder also counts the matches with offset 0 it decodes, which the LZ4 format
//! forbids and the C library decodes as zero bytes. The AEDAT4 reader walks LZ4 frames itself and hands this crate one
//! block at a time.

use core::ffi::{c_char, c_int};

extern "C" {
    // csrc/unievent_lz4.c: LZ4_decompress_safe_usingDict(src, dst, src_size, dst_capacity, dst - dict_size, dict_size)
    // of LZ4 1.10: decodes `src_size` bytes at `src` into at most `dst_capacity` bytes at `dst`, with the `dict_size`
    // bytes below `dst` as the preceding history; the decoded size, or a negative number for a block it refuses, and
    // in `zero_offsets` the matches with offset 0 of a block it decodes. It never reads outside `src` and the
    // dictionary nor writes past `dst_capacity`.
    fn event_vision_sdk_lz4_decode(src: *const c_char, dst: *mut c_char, src_size: c_int, dst_capacity: c_int, dict_size: c_int, zero_offsets: *mut usize) -> c_int;
}

/// Decodes the LZ4 block `src` after the contents of `out`, at most `max` bytes, with the last `history` bytes of
/// `out` as the history the block may refer to (0 for an independent block). Returns the bytes appended and the
/// matches with offset 0 among them, or `None` when the C decoder refuses the block, `out` then unchanged.
pub fn decode_block(src: &[u8], out: &mut Vec<u8>, max: usize, history: usize) -> Option<(usize, u64)> {
    let (src_len, cap) = (c_int::try_from(src.len()).ok()?, c_int::try_from(max).ok()?);
    let history = history.min(out.len()).min(c_int::MAX as usize);
    out.reserve(max);
    let len = out.len();
    let mut zeros = 0usize;
    // SAFETY: `out` holds `len` initialized bytes and room for `max` more; the dictionary is the `history` initialized
    // bytes just below `dst`, `src` is a whole slice, and the decoder writes at most `cap` = `max` bytes at `dst`.
    let n = unsafe {
        let dst = out.as_mut_ptr().add(len);
        event_vision_sdk_lz4_decode(src.as_ptr().cast(), dst.cast(), src_len, cap, history as c_int, &mut zeros)
    };
    let n = usize::try_from(n).ok()?;
    // SAFETY: the decoder wrote `n <= max` bytes at `len`, within the capacity reserved above.
    unsafe { out.set_len(len + n.min(max)) };
    Some((n.min(max), zeros as u64))
}

extern "C" {
    fn event_vision_sdk_dv_scan(r: *const u8, n: usize, kk: u32) -> u32;
    fn event_vision_sdk_dv_write(r: *const u8, n: usize, d: *mut u8);
    fn event_vision_sdk_dv_scan_write(r: *const u8, n: usize, kk: u32, d: *mut u8) -> u32;
}

pub const DV_NEGATIVE: u32 = 1;
pub const DV_FLAGGED: u32 = 2;
pub const DV_UNORDERED: u32 = 4;

pub fn dv_scan(recs: &[u8], kk: u32) -> u32 {
    let n = recs.len() / 16;
    unsafe { event_vision_sdk_dv_scan(recs.as_ptr(), n, kk) }
}

pub fn dv_scan_write(recs: &[u8], kk: u32, out: &mut [unievent_core::EventCD]) -> u32 {
    let n = recs.len() / 16;
    assert!(out.len() >= n, "dv_scan_write: {n} records into {} slots", out.len());
    unsafe { event_vision_sdk_dv_scan_write(recs.as_ptr(), n, kk, out.as_mut_ptr().cast()) }
}

pub fn dv_write(recs: &[u8], out: &mut [unievent_core::EventCD]) {
    let n = recs.len() / 16;
    assert!(out.len() >= n, "dv_write: {n} records into {} slots", out.len());
    unsafe { event_vision_sdk_dv_write(recs.as_ptr(), n, out.as_mut_ptr().cast()) }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Block<'a> {
    src: *const u8,
    len: u32,
    raw: u32,
    _src: core::marker::PhantomData<&'a [u8]>,
}

impl<'a> Block<'a> {
    pub fn new(src: &'a [u8], raw: bool) -> Option<Self> {
        Some(Block { src: src.as_ptr(), len: u32::try_from(src.len()).ok()?, raw: raw as u32, _src: core::marker::PhantomData })
    }
}

pub struct Frame<'a> {
    pub blocks: &'a [Block<'a>],
    pub max: usize,
    pub linked: bool,
}

#[repr(C)]
struct Job {
    blk: *const Block<'static>,
    nblk: usize,
    max: usize,
    linked: usize,
    out: *mut u8,
    len: i64,
    zeros: u64,
}

extern "C" {
    fn event_vision_sdk_lz4_frames(jobs: *mut Job, n: usize);
}

pub fn decode_frames(frames: &[Option<Frame<'_>>], outs: &mut [Vec<u8>], zeros: &mut [Option<u64>]) {
    assert!(outs.len() >= frames.len() && zeros.len() >= frames.len(), "decode_frames: {} frames, {} outputs, {} counts", frames.len(), outs.len(), zeros.len());
    let mut jobs = Vec::with_capacity(frames.len());
    let mut at = Vec::with_capacity(frames.len());
    for (i, (f, out)) in frames.iter().zip(outs.iter_mut()).enumerate() {
        out.clear();
        zeros[i] = None;
        let Some(f) = f else { continue };
        if f.max == 0 || f.max > 4 << 20 || f.blocks.iter().any(|b| b.len == 0 || b.len as usize > f.max) {
            continue;
        }
        let room = f.blocks.iter().fold(128usize, |r, b| r.saturating_add(if b.raw != 0 { b.len as usize } else { f.max.min(255 * b.len as usize + 64) }));
        if room > isize::MAX as usize >> 1 {
            continue;
        }
        out.reserve(room);
        jobs.push(Job { blk: f.blocks.as_ptr().cast(), nblk: f.blocks.len(), max: f.max, linked: f.linked as usize, out: out.as_mut_ptr(), len: -1, zeros: 0 });
        at.push(i);
    }
    unsafe { event_vision_sdk_lz4_frames(jobs.as_mut_ptr(), jobs.len()) };
    for (j, &i) in jobs.iter().zip(&at) {
        if j.len >= 0 {
            unsafe { outs[i].set_len(j.len as usize) };
            zeros[i] = Some(j.zeros);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastPacket {
    pub offset: u64,
    pub size: u32,
    pub elements: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastMeta {
    pub first_t: i64,
    pub last_t: i64,
    pub events: u64,
    pub zeros: u64,
    pub status: u32,
    pub flags: u32,
}

#[cfg(ue_aedat_fast)]
extern "C" {
    fn event_vision_sdk_a4_run(fd: i32, fsize: u64, pk: *const FastPacket, pre: *const usize, np: usize, dst: *mut unievent_core::EventCD, meta: *mut FastMeta, kk: u32, comp: i32, nthreads: i32) -> i32;
}

pub fn aedat_fast_available() -> bool {
    #[cfg(ue_aedat_fast)]
    {
        static HAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAVE.get_or_init(|| {
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("bmi2") && std::is_x86_feature_detected!("avx2")
        })
    }
    #[cfg(not(ue_aedat_fast))]
    false
}

#[allow(clippy::too_many_arguments)]
pub fn aedat_fast_run(fd: i32, file_size: u64, packets: &[FastPacket], rows: &[usize], out: &mut [unievent_core::EventCD], meta: &mut [FastMeta], kk: u32, lz4_high: bool, threads: usize) -> bool {
    let n = packets.len();
    assert!(rows.len() == n + 1 && meta.len() == n, "aedat_fast_run: {n} packets, {} row bounds, {} results", rows.len(), meta.len());
    assert!(rows[0] == 0 && rows[n] <= out.len(), "aedat_fast_run: rows end at {} past {} slots", rows[n], out.len());
    for (i, p) in packets.iter().enumerate() {
        assert!(rows[i] <= rows[i + 1] && p.elements == (rows[i + 1] - rows[i]) as i64, "aedat_fast_run: packet {i} holds {} rows, not its {} elements", rows[i + 1].wrapping_sub(rows[i]), p.elements);
    }
    if !aedat_fast_available() || n == 0 {
        return n == 0;
    }
    #[cfg(ue_aedat_fast)]
    {
        let threads = threads.clamp(1, 64) as i32;
        unsafe { event_vision_sdk_a4_run(fd, file_size, packets.as_ptr(), rows.as_ptr(), n, out.as_mut_ptr(), meta.as_mut_ptr(), kk, if lz4_high { 2 } else { 1 }, threads) == 0 }
    }
    #[cfg(not(ue_aedat_fast))]
    {
        let _ = (fd, file_size, kk, lz4_high, threads);
        false
    }
}
