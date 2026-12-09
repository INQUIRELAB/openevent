//! EVT 2.0 push decoder (32-bit little-endian words).
//!
//! Layout (docs.prophesee.ai/stable/data/encoding_formats/evt2.html; OpenEB `evt2_event_types.h`):
//!   type = bits 31..28: 0x0 CD OFF, 0x1 CD ON, 0x8 TIME_HIGH, 0xA EXT_TRIGGER, 0xD IMU, 0xE OTHERS, 0xF CONTINUED
//!   CD:          ts6 = 27..22, x = 21..11, y = 10..0
//!   TIME_HIGH:   ts28 = 27..0 (timestamp bits 33..6)
//!   EXT_TRIGGER: ts6 = 27..22, id = 12..8, value = 0
//!   OTHERS:      ts6 = 27..22, class = 16, subtype = 15..0; an optional CONTINUED word carries 28 payload bits
//!
//! OpenEB semantics kept: words before the first TIME_HIGH are dropped; time is shifted to the first TIME_HIGH;
//! CD time = TIME_HIGH base + ts6; a wrap is counted when TIME_HIGH falls back by at least (2^34 - 64) - 10000.
//! Deliberate differences: (1) OpenEB decides whether a buffer may contain a wrap from the buffer's last TIME_HIGH
//! only, so its output can depend on chunking in corrupt streams; this decoder tests every TIME_HIGH, which equals
//! OpenEB on well-formed streams and is chunk-independent. (2) Drops and reserved words are counted.
//! A reset starts a fresh time origin in its epoch, so FirstTimeHigh timestamps stay nonnegative.
//! (3) An optional geometry check (off by default, as in OpenEB).

use crate::carry::{feed, Carry, Runner};
use crate::{open_epoch, Decoder, Epochs, EvtFormat, TimeBase};
use unievent_core::{put_cd, CdSpare, EventCD, Filled, Geometry, RowRange, Sink};
use unievent_evidence::DecodeCounters;

const MAX_TIMESTAMP: i64 = ((1i64 << 28) - 1) << 6;
const LOOP_THRESHOLD: i64 = 10_000;
const TIME_LOOP: i64 = MAX_TIMESTAMP + (1 << 6);
/// Record slots asked of a sink at a time.
const LEND: usize = 4096;

#[inline(always)]
fn cd_x(w: u32) -> u16 {
    ((w >> 11) & 0x7FF) as u16
}
#[inline(always)]
fn cd_y(w: u32) -> u16 {
    (w & 0x7FF) as u16
}
#[inline(always)]
fn cd_dt(w: u32) -> i64 {
    ((w >> 22) & 0x3F) as i64
}

/// The final admission decision is shared with portable assertion tests. The SIMD path computes
/// both reductions from the same loaded words that supply the output columns.
#[cfg(any(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"), target_arch = "x86_64", test))]
#[inline(always)]
fn block_admitted(all_cd: bool, in_geometry: bool, strict: bool, room: usize) -> bool {
    room >= 4 && all_cd && (!strict || in_geometry)
}

#[cfg(all(test, any(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"), target_arch = "x86_64")))]
static BLOCK_HITS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
static PLAIN_RUNS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

type Gate = crate::BlockGate<3, 1, 24>;

/// Combine a block's loaded-lane flag with its full-timestamp predecessor, retaining the last CD.
#[cfg(any(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"), target_arch = "x86_64", test))]
#[inline(always)]
fn block_cd_history(previous: &mut i64, back: &mut bool, ts: [i64; 4], interior_back: bool) {
    *back |= interior_back;
    *back |= ts[0] < *previous;
    *previous = ts[3];
}

#[cfg(target_arch = "x86_64")]
struct Sse2Block {
    x: core::arch::x86_64::__m128i,
    y: core::arch::x86_64::__m128i,
    p: core::arch::x86_64::__m128i,
    t: [core::arch::x86_64::__m128i; 2],
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn sse2_block(bytes: &[u8; 16], base: i64, (gw, gh, strict): (u16, u16, bool), room: usize, previous: &mut i64, back: &mut bool) -> Result<Sse2Block, usize> {
    use core::arch::x86_64::*;
    unsafe {
        let words = _mm_loadu_si128(bytes.as_ptr().cast());
        let cd = _mm_cmpeq_epi32(_mm_and_si128(words, _mm_set1_epi32(0xE000_0000u32 as i32)), _mm_setzero_si128());
        let x = _mm_and_si128(_mm_srli_epi32::<11>(words), _mm_set1_epi32(0x7ff));
        let y = _mm_and_si128(words, _mm_set1_epi32(0x7ff));
        let cd_lanes = _mm_movemask_epi8(cd) as u32;
        let ok = if strict { _mm_movemask_epi8(_mm_and_si128(cd, _mm_and_si128(_mm_cmpgt_epi32(_mm_set1_epi32(i32::from(gw)), x), _mm_cmpgt_epi32(_mm_set1_epi32(i32::from(gh)), y)))) as u32 } else { cd_lanes };
        if !block_admitted(cd_lanes == 0xFFFF, ok == 0xFFFF, strict, room) {
            return Err(if ok == 0xFFFF { 4 } else { (31 - (!ok & 0xFFFF).leading_zeros() as usize) / 4 + 1 });
        }
        let dt = _mm_and_si128(_mm_srli_epi32::<22>(words), _mm_set1_epi32(0x3f));
        let b = _mm_set1_epi64x(base);
        let t = [_mm_add_epi64(_mm_unpacklo_epi32(dt, _mm_setzero_si128()), b), _mm_add_epi64(_mm_unpackhi_epi32(dt, _mm_setzero_si128()), b)];
        let interior_back = _mm_movemask_epi8(_mm_cmplt_epi32(dt, _mm_slli_si128::<4>(dt))) != 0;
        let ts: [i64; 4] = core::mem::transmute(t);
        block_cd_history(previous, back, ts, interior_back);
        #[cfg(test)]
        BLOCK_HITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        Ok(Sse2Block { x, y, p: _mm_srli_epi32::<28>(words), t })
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
enum WideDst {
    Records(*mut EventCD),
    Columns(*mut u16, *mut u16, *mut u8, *mut i64),
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::WideDst;
    use core::arch::x86_64::*;
    use core::sync::atomic::{AtomicU8, Ordering};

    #[cfg(test)]
    extern crate std;
    #[cfg(test)]
    std::thread_local! {
        pub(super) static WIDE_HITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
        pub(super) static WIDE512_HITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
        pub(super) static NO_512: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
        pub(super) static NO_AVX2: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    static AVX2: AtomicU8 = AtomicU8::new(0);
    static AVX512: AtomicU8 = AtomicU8::new(0);

    #[inline(always)]
    pub(super) fn usable512() -> bool {
        if cfg!(miri) {
            return false;
        }
        #[cfg(test)]
        if NO_512.with(|c| c.get()) {
            return false;
        }
        match AVX512.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => detect512(),
        }
    }

    #[cold]
    fn detect512() -> bool {
        #[allow(unused_unsafe)]
        let ok = avx2() && unsafe {
            let e = __cpuid_count(7, 0).ebx;
            e & (1 << 16) != 0 && e & (1 << 30) != 0 && e & (1 << 31) != 0 && xcr0() & 0xE6 == 0xE6
        };
        AVX512.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
        ok
    }

    #[inline(always)]
    pub(super) fn usable() -> bool {
        if cfg!(miri) {
            return false;
        }
        #[cfg(test)]
        if NO_AVX2.with(|c| c.get()) {
            return false;
        }
        avx2()
    }

    #[inline(always)]
    fn avx2() -> bool {
        match AVX2.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => detect(),
        }
    }

    #[cold]
    fn detect() -> bool {
        #[allow(unused_unsafe)]
        let ok = unsafe {
            let l1 = __cpuid(1);
            let os = l1.ecx & (1 << 27) != 0 && l1.ecx & (1 << 28) != 0 && l1.ecx & (1 << 23) != 0 && xcr0() & 6 == 6;
            os && __cpuid(0).eax >= 7 && __cpuid_count(7, 0).ebx & (1 << 5) != 0
        };
        AVX2.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
        ok
    }

    #[target_feature(enable = "xsave")]
    unsafe fn xcr0() -> u64 {
        _xgetbv(0)
    }

    const fn pack_table() -> [u64; 256] {
        let mut t = [0u64; 256];
        let mut m = 0;
        while m < 256 {
            let (mut k, mut i, mut v) = (0, 0, 0u64);
            while i < 8 {
                if m >> i & 1 == 1 {
                    v |= (i as u64) << (8 * k);
                    k += 1;
                }
                i += 1;
            }
            t[m] = v;
            m += 1;
        }
        t
    }
    static PACK: [u64; 256] = pack_table();

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn up1(v: __m256i) -> __m256i {
        _mm256_alignr_epi8::<12>(v, _mm256_permute2x128_si256::<0x08>(v, v))
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn up2(v: __m256i) -> __m256i {
        _mm256_alignr_epi8::<8>(v, _mm256_permute2x128_si256::<0x08>(v, v))
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn prefix_max(v: __m256i) -> __m256i {
        let m = _mm256_max_epi32(v, up1(v));
        let m = _mm256_max_epi32(m, up2(m));
        _mm256_max_epi32(m, _mm256_permute2x128_si256::<0x08>(m, m))
    }

    #[target_feature(enable = "avx2,popcnt")]
    pub(super) unsafe fn run<const STRICT: bool>(dst: WideDst, r: &mut &[u8], b: &mut i64, last: &mut i64, back: &mut bool, j: &mut usize, end: usize, full_shift: i64, (gw, gh): (u16, u16)) -> usize {
        let d = b.wrapping_sub(full_shift);
        if r.len() < 32 || end - *j < 8 || !(0..1 << 34).contains(&d) || d & 63 != 0 {
            return 0;
        }
        let (start, b0) = (*j, *b);
        let (mut rr, mut jj, mut flag) = (*r, *j, false);
        let rb0 = _mm256_set1_epi32((d >> 6) as i32);
        let mut base = rb0;
        let mut prev = _mm256_set1_epi32(last.saturating_sub(b0).clamp(0, i32::MAX as i64) as i32);
        let b0v = _mm256_set1_epi64x(b0);
        let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let first = _mm256_setr_epi32(-1, 0, 0, 0, 0, 0, 0, 0);
        let (zero, seven, span) = (_mm256_setzero_si256(), _mm256_set1_epi32(7), _mm256_set1_epi32((1 << 24) - 1));
        while rr.len() >= 32 && end - jj >= 8 {
            let w = _mm256_loadu_si256(rr.as_ptr().cast());
            let ty = _mm256_srli_epi32::<28>(w);
            let cd = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), ty);
            let th = _mm256_cmpeq_epi32(ty, _mm256_set1_epi32(8));
            let known = _mm256_or_si256(_mm256_or_si256(cd, th), _mm256_cmpeq_epi32(ty, _mm256_set1_epi32(15)));
            let raw = _mm256_and_si256(w, _mm256_set1_epi32(0x0FFF_FFFF));
            let br = _mm256_max_epi32(prefix_max(_mm256_and_si256(th, raw)), base);
            let odd = _mm256_or_si256(_mm256_and_si256(th, _mm256_cmpgt_epi32(br, raw)), _mm256_cmpgt_epi32(_mm256_sub_epi32(br, rb0), span));
            let mut refuse = _mm256_movemask_epi8(known) != -1 || _mm256_testz_si256(odd, odd) == 0;
            if STRICT {
                let x = _mm256_and_si256(_mm256_srli_epi32::<11>(w), _mm256_set1_epi32(0x7ff));
                let y = _mm256_and_si256(w, _mm256_set1_epi32(0x7ff));
                let inside = _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(i32::from(gw)), x), _mm256_cmpgt_epi32(_mm256_set1_epi32(i32::from(gh)), y));
                let out = _mm256_andnot_si256(inside, cd);
                refuse |= _mm256_testz_si256(out, out) == 0;
            }
            if refuse {
                break;
            }
            let m = _mm256_movemask_ps(_mm256_castsi256_ps(cd)) as usize;
            let n = m.count_ones() as usize;
            let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(PACK[m] as i64));
            let cw = _mm256_permutevar8x32_epi32(w, idx);
            let cb = _mm256_permutevar8x32_epi32(br, idx);
            let valid = _mm256_cmpgt_epi32(_mm256_set1_epi32(n as i32), lanes);
            let rel = _mm256_and_si256(valid, _mm256_or_si256(_mm256_slli_epi32::<6>(_mm256_sub_epi32(cb, rb0)), _mm256_and_si256(_mm256_srli_epi32::<22>(cw), _mm256_set1_epi32(0x3f))));
            let desc = _mm256_and_si256(valid, _mm256_cmpgt_epi32(_mm256_or_si256(up1(rel), _mm256_and_si256(prev, first)), rel));
            flag |= _mm256_testz_si256(desc, desc) == 0;
            if n > 0 {
                prev = _mm256_permutevar8x32_epi32(rel, _mm256_set1_epi32(n as i32 - 1));
            }
            base = _mm256_permutevar8x32_epi32(br, seven);
            let ta = _mm256_add_epi64(_mm256_unpacklo_epi32(rel, zero), b0v);
            let tb = _mm256_add_epi64(_mm256_unpackhi_epi32(rel, zero), b0v);
            let x = _mm256_and_si256(_mm256_srli_epi32::<11>(cw), _mm256_set1_epi32(0x7ff));
            let y = _mm256_and_si256(cw, _mm256_set1_epi32(0x7ff));
            let p = _mm256_srli_epi32::<28>(cw);
            match dst {
                WideDst::Records(at) => {
                    let xy = _mm256_or_si256(x, _mm256_slli_epi32::<16>(y));
                    let (la, lb) = (_mm256_unpacklo_epi32(xy, p), _mm256_unpackhi_epi32(xy, p));
                    let (r04, r15) = (_mm256_unpacklo_epi64(la, ta), _mm256_unpackhi_epi64(la, ta));
                    let (r26, r37) = (_mm256_unpacklo_epi64(lb, tb), _mm256_unpackhi_epi64(lb, tb));
                    let to = at.add(jj).cast::<__m256i>();
                    _mm256_storeu_si256(to, _mm256_permute2x128_si256::<0x20>(r04, r15));
                    _mm256_storeu_si256(to.add(1), _mm256_permute2x128_si256::<0x20>(r26, r37));
                    _mm256_storeu_si256(to.add(2), _mm256_permute2x128_si256::<0x31>(r04, r15));
                    _mm256_storeu_si256(to.add(3), _mm256_permute2x128_si256::<0x31>(r26, r37));
                }
                WideDst::Columns(px, py, pp, pt) => {
                    let k = jj - start;
                    let xy = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(x, y));
                    _mm_storeu_si128(px.add(k).cast(), _mm256_castsi256_si128(xy));
                    _mm_storeu_si128(py.add(k).cast(), _mm256_extracti128_si256::<1>(xy));
                    let p16 = _mm256_packus_epi32(p, p);
                    let p8 = _mm256_packus_epi16(p16, p16);
                    _mm_storel_epi64(pp.add(k).cast(), _mm_unpacklo_epi32(_mm256_castsi256_si128(p8), _mm256_extracti128_si256::<1>(p8)));
                    _mm256_storeu_si256(pt.add(k).cast(), _mm256_permute2x128_si256::<0x20>(ta, tb));
                    _mm256_storeu_si256(pt.add(k + 4).cast(), _mm256_permute2x128_si256::<0x31>(ta, tb));
                }
            }
            jj += n;
            rr = &rr[32..];
            #[cfg(test)]
            WIDE_HITS.with(|c| c.set(c.get() + 1));
        }
        if rr.len() == r.len() {
            return 0;
        }
        *b = ((_mm256_cvtsi256_si32(base) as i64) << 6) + full_shift;
        if jj > start {
            *last = match dst {
                WideDst::Records(at) => (*at.add(jj - 1)).t,
                WideDst::Columns(_, _, _, pt) => *pt.add(jj - start - 1),
            };
        }
        *back |= flag;
        (*r, *j) = (rr, jj);
        jj - start
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
    pub(super) unsafe fn run512<const STRICT: bool>(dst: WideDst, r: &mut &[u8], b: &mut i64, last: &mut i64, back: &mut bool, j: &mut usize, end: usize, full_shift: i64, (gw, gh): (u16, u16)) -> usize {
        let d = b.wrapping_sub(full_shift);
        if r.len() < 64 || end - *j < 16 || !(0..1 << 34).contains(&d) || d & 63 != 0 {
            return 0;
        }
        let (start, b0) = (*j, *b);
        let (mut rr, mut jj, mut flag) = (*r, *j, false);
        let rb0 = _mm512_set1_epi32((d >> 6) as i32);
        let mut base = rb0;
        let mut prev = _mm512_set1_epi32(last.saturating_sub(b0).clamp(0, i32::MAX as i64) as i32);
        let b0v = _mm512_set1_epi64(b0);
        let zero = _mm512_setzero_si512();
        let span = _mm512_set1_epi32((1 << 24) - 1);
        while rr.len() >= 64 && end - jj >= 16 {
            let w = _mm512_loadu_si512(rr.as_ptr().cast());
            let ty = _mm512_srli_epi32::<28>(w);
            let cd = _mm512_cmplt_epu32_mask(ty, _mm512_set1_epi32(2));
            let th = _mm512_cmpeq_epi32_mask(ty, _mm512_set1_epi32(8));
            let f = _mm512_cmpeq_epi32_mask(ty, _mm512_set1_epi32(15));
            let raw = _mm512_and_si512(w, _mm512_set1_epi32(0x0FFF_FFFF));
            let v = _mm512_maskz_mov_epi32(th, raw);
            let m = _mm512_max_epi32(v, _mm512_alignr_epi32::<15>(v, zero));
            let m = _mm512_max_epi32(m, _mm512_alignr_epi32::<14>(m, zero));
            let m = _mm512_max_epi32(m, _mm512_alignr_epi32::<12>(m, zero));
            let m = _mm512_max_epi32(m, _mm512_alignr_epi32::<8>(m, zero));
            let br = _mm512_max_epi32(m, base);
            let odd = _mm512_mask_cmpgt_epi32_mask(th, br, raw) | _mm512_cmpgt_epi32_mask(_mm512_sub_epi32(br, rb0), span);
            let mut refuse = (cd | th | f) != 0xFFFF || odd != 0;
            if STRICT {
                let x = _mm512_and_si512(_mm512_srli_epi32::<11>(w), _mm512_set1_epi32(0x7ff));
                let y = _mm512_and_si512(w, _mm512_set1_epi32(0x7ff));
                let inside = _mm512_cmplt_epi32_mask(x, _mm512_set1_epi32(i32::from(gw))) & _mm512_cmplt_epi32_mask(y, _mm512_set1_epi32(i32::from(gh)));
                refuse |= cd & !inside != 0;
            }
            if refuse {
                break;
            }
            let n = (cd as u32).count_ones() as usize;
            let cw = _mm512_maskz_compress_epi32(cd, w);
            let cb = _mm512_maskz_compress_epi32(cd, br);
            let valid = ((1u32 << n) - 1) as u16;
            let rel = _mm512_maskz_or_epi32(valid, _mm512_slli_epi32::<6>(_mm512_sub_epi32(cb, rb0)), _mm512_and_si512(_mm512_srli_epi32::<22>(cw), _mm512_set1_epi32(0x3f)));
            flag |= _mm512_mask_cmpgt_epi32_mask(valid, _mm512_alignr_epi32::<15>(rel, prev), rel) != 0;
            if n > 0 {
                prev = _mm512_permutexvar_epi32(_mm512_set1_epi32(n as i32 - 1), rel);
            }
            base = _mm512_permutexvar_epi32(_mm512_set1_epi32(15), br);
            let t_lo = _mm512_add_epi64(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(rel)), b0v);
            let t_hi = _mm512_add_epi64(_mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(rel)), b0v);
            let x = _mm512_and_si512(_mm512_srli_epi32::<11>(cw), _mm512_set1_epi32(0x7ff));
            let y = _mm512_and_si512(cw, _mm512_set1_epi32(0x7ff));
            let p = _mm512_srli_epi32::<28>(cw);
            match dst {
                WideDst::Records(at) => {
                    let xy = _mm512_or_si512(x, _mm512_slli_epi32::<16>(y));
                    let l_lo = _mm512_or_si512(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(xy)), _mm512_slli_epi64::<32>(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(p))));
                    let l_hi = _mm512_or_si512(_mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(xy)), _mm512_slli_epi64::<32>(_mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(p))));
                    let (i0, i1) = (_mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15));
                    for (h, (l, t)) in [(l_lo, t_lo), (l_hi, t_hi)].into_iter().enumerate() {
                        let (a, c) = (_mm512_unpacklo_epi64(l, t), _mm512_unpackhi_epi64(l, t));
                        let to = at.add(jj + 8 * h).cast::<__m512i>();
                        _mm512_storeu_si512(to, _mm512_permutex2var_epi64(a, i0, c));
                        _mm512_storeu_si512(to.add(1), _mm512_permutex2var_epi64(a, i1, c));
                    }
                }
                WideDst::Columns(px, py, pp, pt) => {
                    let k = jj - start;
                    _mm256_storeu_si256(px.add(k).cast(), _mm512_cvtepi32_epi16(x));
                    _mm256_storeu_si256(py.add(k).cast(), _mm512_cvtepi32_epi16(y));
                    _mm_storeu_si128(pp.add(k).cast(), _mm512_cvtepi32_epi8(p));
                    _mm512_storeu_si512(pt.add(k).cast(), t_lo);
                    _mm512_storeu_si512(pt.add(k + 8).cast(), t_hi);
                }
            }
            jj += n;
            rr = &rr[64..];
            #[cfg(test)]
            WIDE512_HITS.with(|c| c.set(c.get() + 1));
        }
        if rr.len() == r.len() {
            return 0;
        }
        *b = ((_mm_cvtsi128_si32(_mm512_castsi512_si128(base)) as i64) << 6) + full_shift;
        if jj > start {
            *last = match dst {
                WideDst::Records(at) => (*at.add(jj - 1)).t,
                WideDst::Columns(_, _, _, pt) => *pt.add(jj - start - 1),
            };
        }
        *back |= flag;
        (*r, *j) = (rr, jj);
        jj - start
    }
}

trait CdWriter {
    const BLOCKS: bool = false;
    const BOUNDED: bool = false;
    fn put(&mut self, j: usize, x: u16, y: u16, p: u8, t: i64);
    #[cfg(target_arch = "x86_64")]
    fn wide(&mut self) -> Option<WideDst> { None }
    #[cfg(target_arch = "x86_64")]
    unsafe fn wide_done(&mut self, _: usize) {}
    fn block(&mut self, _: usize, _: &[u8; 16], _: i64, _: (u16, u16, bool), _: usize, _: &mut i64, _: &mut bool) -> Result<(), usize> { Err(4) }
}

struct Slots<'a, const WIDE: bool>(&'a mut [EventCD]);
impl<const WIDE: bool> CdWriter for Slots<'_, WIDE> {
    #[cfg(target_arch = "x86_64")]
    const BLOCKS: bool = true;
    #[inline(always)]
    fn put(&mut self, j: usize, x: u16, y: u16, p: u8, t: i64) { put_cd(&mut self.0[j], x, y, p, t); }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn wide(&mut self) -> Option<WideDst> { WIDE.then(|| WideDst::Records(self.0.as_mut_ptr())) }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn block(&mut self, j: usize, bytes: &[u8; 16], base: i64, geometry: (u16, u16, bool), room: usize, previous: &mut i64, back: &mut bool) -> Result<(), usize> {
        use core::arch::x86_64::*;
        let Sse2Block { x, y, p, t } = sse2_block(bytes, base, geometry, room, previous, back)?;
        let dst = &mut self.0[j..j + 4];
        unsafe {
            let xy = _mm_or_si128(x, _mm_slli_epi32::<16>(y));
            let (lo, hi) = (_mm_unpacklo_epi32(xy, p), _mm_unpackhi_epi32(xy, p));
            let at = dst.as_mut_ptr().cast::<__m128i>();
            _mm_storeu_si128(at, _mm_unpacklo_epi64(lo, t[0]));
            _mm_storeu_si128(at.add(1), _mm_unpackhi_epi64(lo, t[0]));
            _mm_storeu_si128(at.add(2), _mm_unpacklo_epi64(hi, t[1]));
            _mm_storeu_si128(at.add(3), _mm_unpackhi_epi64(hi, t[1]));
        }
        Ok(())
    }
}

impl CdWriter for CdSpare<'_> {
    const BOUNDED: bool = true;
    #[cfg(any(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"), target_arch = "x86_64"))]
    const BLOCKS: bool = true;
    #[inline(always)]
    fn put(&mut self, _: usize, x: u16, y: u16, p: u8, t: i64) { self.push(x, y, p, t); }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn wide(&mut self) -> Option<WideDst> {
        let (x, y, p, t) = self.next_rows();
        Some(WideDst::Columns(x, y, p, t))
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn wide_done(&mut self, n: usize) { unsafe { self.assume_pushed(n) } }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn block(&mut self, _: usize, bytes: &[u8; 16], base: i64, geometry: (u16, u16, bool), room: usize, previous: &mut i64, back: &mut bool) -> Result<(), usize> {
        use core::arch::x86_64::*;
        let Sse2Block { x, y, p, t } = sse2_block(bytes, base, geometry, room, previous, back)?;
        let (xy, ps, ts): ([[u16; 4]; 2], u32, [i64; 4]) = unsafe {
            let p16 = _mm_packs_epi32(p, p);
            (core::mem::transmute(_mm_packs_epi32(x, y)), _mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)) as u32, core::mem::transmute(t))
        };
        self.extend_columns(xy[0], xy[1], ps.to_le_bytes(), ts);
        Ok(())
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
    #[inline(always)]
    fn block(&mut self, _: usize, bytes: &[u8; 16], base: i64, (gw, gh, strict): (u16, u16, bool), room: usize, previous: &mut i64, back: &mut bool) -> Result<(), usize> {
        use core::arch::aarch64::*;
        // SAFETY: AArch64 has NEON; the array supplies 16 readable bytes. Every vector lane is initialized,
        // the transmuted arrays have identical layouts, and extend_columns checks the destination room.
        unsafe {
            let words = vld1q_u32(bytes.as_ptr().cast());
            let ty = vshrq_n_u32::<28>(words);
            let x = vandq_u32(vshrq_n_u32::<11>(words), vdupq_n_u32(0x7ff));
            let y = vandq_u32(words, vdupq_n_u32(0x7ff));
            let all_cd = vmaxvq_u32(ty) <= 1;
            let in_geometry = vmaxvq_u32(x) < u32::from(gw) && vmaxvq_u32(y) < u32::from(gh);
            if !block_admitted(all_cd, in_geometry, strict, room) { return Err(4); }
            let dt = vandq_u32(vshrq_n_u32::<22>(words), vdupq_n_u32(0x3f));
            let lo = vaddq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(dt))), vdupq_n_s64(base));
            let hi = vaddq_s64(vreinterpretq_s64_u64(vmovl_high_u32(dt)), vdupq_n_s64(base));
            let xs: [u16; 4] = core::mem::transmute(vmovn_u32(x));
            let ys: [u16; 4] = core::mem::transmute(vmovn_u32(y));
            let p8 = vmovn_u16(vcombine_u16(vmovn_u32(ty), vdup_n_u16(0)));
            let ps = vget_lane_u32::<0>(vreinterpret_u32_u8(p8)).to_le_bytes();
            let ts: [i64; 4] = core::mem::transmute([lo, hi]);
            // Adjacent LOW lanes share this base; the first CD compares full time across blocks/runs.
            let prior = vextq_u32::<3>(vdupq_n_u32(0), dt);
            let interior_back = vmaxvq_u32(vcltq_u32(dt, prior)) != 0;
            block_cd_history(previous, back, ts, interior_back);
            self.extend_columns(xs, ys, ps, ts);
            #[cfg(test)]
            BLOCK_HITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }
}

/// The run of CD and forward TIME_HIGH words at the start of `rest`, at most `room` events, each CD word handed to
/// `put(j, x, y, p, t)` with `j` counting from 0; `rest` and `base` move past the run. Stops before any other word, a
/// TIME_HIGH that goes back (a loop or a reset), and an event outside a strict geometry: the general path takes those,
/// with their counters. Returns the events put.
#[inline(always)]
fn cd_run<W: CdWriter>(rest: &mut &[u8], base: &mut i64, previous: &mut i64, first: &mut Option<i64>, regressions: &mut u64, full_shift: i64, (gw, gh, strict): (u16, u16, bool), room: usize, cooldown: &mut usize, gate: &mut Gate, writer: &mut W) -> (usize, bool) {
    if strict {
        cd_run_in::<true, W>(rest, base, previous, first, regressions, full_shift, (gw, gh), room, cooldown, gate, writer)
    } else {
        cd_run_in::<false, W>(rest, base, previous, first, regressions, full_shift, (gw, gh), room, cooldown, gate, writer)
    }
}

#[inline(always)]
fn cd_run_in<const STRICT: bool, W: CdWriter>(rest: &mut &[u8], base: &mut i64, previous: &mut i64, first: &mut Option<i64>, regressions: &mut u64, full_shift: i64, (gw, gh): (u16, u16), room: usize, cooldown: &mut usize, gate: &mut Gate, writer: &mut W) -> (usize, bool) {
    let strict = STRICT;
    let (start, mut back, mut order) = (*base, false, 0i64);
    let mut last = if *previous == i64::MIN { start } else { *previous };
    let (mut r, mut b, mut j) = (*rest, *base, 0);
    'call: loop {
        if W::BLOCKS && cfg!(target_arch = "x86_64") && gate.plain > 0 {
            #[cfg(test)]
            PLAIN_RUNS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            let (from, end) = (r.len(), if W::BOUNDED { room.min(j + gate.plain) } else { room });
            #[cfg(target_arch = "x86_64")]
            let (wide, mut skip) = (wide::usable(), gate.wide);
            while j < end {
                #[cfg(target_arch = "x86_64")]
                if wide {
                    if skip == 0 {
                        if let Some(dst) = writer.wide() {
                            let len = r.len();
                            if wide::usable512() {
                                unsafe {
                                    let n = wide::run512::<STRICT>(dst, &mut r, &mut b, &mut last, &mut back, &mut j, end, full_shift, (gw, gh));
                                    writer.wide_done(n);
                                }
                            }
                            if let Some(dst) = writer.wide() {
                                unsafe {
                                    let n = wide::run::<STRICT>(dst, &mut r, &mut b, &mut last, &mut back, &mut j, end, full_shift, (gw, gh));
                                    writer.wide_done(n);
                                }
                            }
                            gate.backoff = if r.len() < len { 8 } else { (2 * gate.backoff).clamp(8, 1024) };
                        }
                        skip = gate.backoff.max(8);
                        if j >= end {
                            break;
                        }
                    }
                    skip -= 1;
                }
                let Some((word, after)) = r.split_first_chunk::<4>() else { break };
                let w = u32::from_le_bytes(*word);
                if w >> 28 <= 1 {
                    let (x, y) = (cd_x(w), cd_y(w));
                    if strict && !(x < gw && y < gh) {
                        break;
                    }
                    let t = cd_dt(w) + b;
                    order |= t.wrapping_sub(last);
                    last = t;
                    writer.put(j, x, y, (w >> 28) as u8, t);
                    j += 1;
                    r = after;
                } else if w >> 28 == 0x8 {
                    let high = (((w & 0x0FFF_FFFF) as i64) << 6) + full_shift;
                    if high < b {
                        break;
                    }
                    b = high;
                    r = after;
                } else if w >> 28 == 0xF {
                    r = after;
                } else {
                    break;
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                gate.wide = if gate.backoff > 8 { skip } else { 0 };
            }
            gate.plain = gate.plain.saturating_sub((from - r.len()) / 4 + 1);
            if !W::BOUNDED || j < end || end == room {
                break 'call;
            }
        }
        let mut scalar = if W::BLOCKS { r.len().saturating_sub(*cooldown).div_ceil(4) } else { usize::MAX };
        'run: loop {
            if scalar == 0 {
                loop {
                    let Some((head, tail)) = r.split_first_chunk::<16>().filter(|_| room - j >= 4) else {
                        scalar = usize::MAX;
                        break;
                    };
                    match writer.block(j, head, b, (gw, gh, strict), room - j, &mut last, &mut back) {
                        Ok(()) => {
                            gate.taken();
                            j += 4;
                            r = tail;
                        }
                        Err(skip) => {
                            // Do not retry overlapping windows, including across a return to the control path.
                            *cooldown = r.len() - 4 * skip;
                            if cfg!(target_arch = "x86_64") && gate.refused() {
                                continue 'call;
                            }
                            scalar = skip;
                            break;
                        }
                    }
                }
            }
            loop {
                if j >= room {
                    break 'run;
                }
                let Some((head, tail)) = r.split_first_chunk::<4>() else { break 'run };
                let w = u32::from_le_bytes(*head);
                let ty = w >> 28;
                if ty <= 1 {
                    let (x, y) = (cd_x(w), cd_y(w));
                    if strict && (x >= gw || y >= gh) {
                        break 'run;
                    }
                    let t = b + cd_dt(w);
                    order |= t.wrapping_sub(last);
                    last = t;
                    writer.put(j, x, y, ty as u8, t);
                    j += 1;
                    r = tail;
                    scalar -= 1;
                    if scalar == 0 {
                        continue 'run;
                    }
                    // a CD word loops straight back
                    continue;
                }
                if ty == 0xF {
                    r = tail;
                    continue;
                }
                if ty != 0x8 {
                    break 'run;
                }
                let new = (((w & 0x0FFF_FFFF) as i64) << 6) + full_shift;
                if new < b {
                    break 'run;
                }
                b = new;
                r = tail;
                scalar = if cfg!(target_arch = "x86_64") { scalar.saturating_sub(1).max(1) } else { scalar - 1 };
                if scalar == 0 {
                    continue 'run;
                }
            }
        }
        break;
    }
    back |= order < 0;
    // Remember a range fork's first CD for its seam, stopping as soon as that CD is found. All consumed CDs
    // passed the geometry check above; forward TIME_HIGHs may precede the first one.
    if first.is_none() && j > 0 {
        let mut b = start;
        for w in rest[..rest.len() - r.len()].chunks_exact(4) {
            let w = u32::from_le_bytes(w.try_into().unwrap());
            if w >> 28 <= 1 {
                *first = Some(b + cd_dt(w));
                break;
            }
            if w >> 28 == 0x8 {
                b = (((w & 0x0FFF_FFFF) as i64) << 6) + full_shift;
            }
        }
    }
    // The common run only gathers a flag. Only a flagged run is counted again record by record.
    if back {
        let (mut b, mut last, mut count) = (start, *previous, 0);
        for w in rest[..rest.len() - r.len()].chunks_exact(4) {
            let w = u32::from_le_bytes(w.try_into().unwrap());
            if w >> 28 <= 1 {
                let t = b + cd_dt(w);
                count += (t < last) as u64;
                last = t;
            } else if w >> 28 == 0x8 {
                b = (((w & 0x0FFF_FFFF) as i64) << 6) + full_shift;
            }
        }
        *regressions += count;
    }
    if j > 0 {
        *previous = last;
    }
    (*rest, *base) = (r, b);
    (j, !back)
}

#[derive(Clone, Debug)]
pub struct Evt2Decoder {
    base_set: bool, prefix: Option<(u64, u64)>,
    base_time: i64,
    /// Immediately previous emitted CD in this epoch (shift is constant within it); MIN means none.
    last_cd: i64,
    /// First CD of a range fork, for its seam with the preceding range.
    first_cd: Option<i64>,
    /// A range reset before its first emitted CD: its first CD cannot compare with the preceding range.
    cd_reset_before_first: bool,
    full_shift: i64,
    shift: u64,
    shift_enabled: bool,
    geometry: Geometry,
    strict_geometry: bool,
    carry: Carry,
    counters: DecodeCounters,
    epochs: Epochs,
}

impl Default for Evt2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Evt2Decoder {
    pub fn prefix(&self) -> Option<(u64, u64)> { self.prefix }
    pub fn new() -> Self {
        Self {
            base_set: false, prefix: None,
            base_time: 0,
            last_cd: i64::MIN,
            first_cd: None,
            cd_reset_before_first: false,
            full_shift: 0,
            shift: 0,
            shift_enabled: true,
            geometry: Geometry::MAX_EVT,
            strict_geometry: false,
            carry: Carry::default(),
            counters: DecodeCounters::default(),
            epochs: Epochs::new(),
        }
    }
    /// Drop (and count) events outside `g`.
    pub fn with_geometry(mut self, g: Geometry) -> Self {
        self.geometry = g;
        self.strict_geometry = true;
        self
    }
    pub fn with_time_base(mut self, tb: TimeBase) -> Self {
        self.shift_enabled = tb == TimeBase::FirstTimeHigh;
        self
    }
    /// Continues the epochs of the decoder this one replaces: its first epoch opens as a restart.
    pub fn with_epochs(mut self, epochs: Epochs) -> Self {
        self.epochs = epochs;
        self
    }
}

/// A decoder's time between words: the base of the next CD word's time and the shift added to each TIME_HIGH.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evt2State {
    pub base_time: i64,
    pub full_shift: i64,
}

/// What a range of whole EVT 2.0 words holds, from a scan that delivers nothing ([`Evt2Decoder::span`]): for a decode
/// that cuts a stream into ranges and writes each range's events into rows laid out from these counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Evt2Span {
    /// CD words delivered (all of them without a strict geometry).
    pub kept: u64,
    /// CD words outside a strict geometry.
    pub dropped: u64,
    /// Words of reserved types (2-7, 9, B, C, D).
    pub reserved: u64,
    /// The first TIME_HIGH's time (bits 33..6), when the range holds one.
    pub first: Option<i64>,
    /// The last TIME_HIGH's time, plus 2^34 for each wrap after the first.
    pub last: i64,
    /// Wraps after the first TIME_HIGH.
    pub loops: u64,
    /// A TIME_HIGH steps back without wrapping (a clock restart), or a trigger or OTHERS word is there: the range is
    /// not decoded on its own.
    pub serial: bool,
}

impl Evt2Decoder {
    /// The time between words, once the first TIME_HIGH has set it.
    pub fn state(&self) -> Option<Evt2State> {
        self.base_set.then_some(Evt2State { base_time: self.base_time, full_shift: self.full_shift })
    }

    /// The counts of `words` (whole words: a trailing part is not read) under this decoder's geometry, delivering
    /// nothing.
    pub fn span(&self, words: &[u8]) -> Evt2Span {
        let (gw, gh, strict) = (self.geometry.width, self.geometry.height, self.strict_geometry);
        let mut s = Evt2Span::default();
        let mut prev: Option<i64> = None;
        for w in words.chunks_exact(4) {
            let w = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            match w >> 28 {
                0 | 1 => {
                    if strict && (cd_x(w) >= gw || cd_y(w) >= gh) {
                        s.dropped += 1;
                    } else {
                        s.kept += 1;
                    }
                }
                0x8 => {
                    let mut v = (((w & 0x0FFF_FFFF) as i64) << 6) + s.loops as i64 * TIME_LOOP;
                    match prev {
                        None => s.first = Some(v),
                        Some(p) if v < p => {
                            if p - v >= MAX_TIMESTAMP - LOOP_THRESHOLD {
                                s.loops += 1;
                                v += TIME_LOOP;
                            } else {
                                s.serial = true;
                            }
                        }
                        Some(_) => {}
                    }
                    prev = Some(v);
                    s.last = v;
                }
                0xA | 0xE => s.serial = true,
                0xF => {}
                _ => s.reserved += 1,
            }
        }
        s
    }

    /// The state after a range of `span` entered at `s`, and the wraps its first TIME_HIGH makes there, as the serial
    /// decoder tests it; `None` when that TIME_HIGH steps back without wrapping or the range is not decoded on its own.
    pub fn after(&self, s: Evt2State, span: &Evt2Span) -> Option<(Evt2State, u64)> {
        if span.serial {
            return None;
        }
        let Some(first) = span.first else { return Some((s, 0)) };
        let (mut shift, mut wraps) = (s.full_shift, 0);
        if first + shift < s.base_time {
            if s.base_time - (first + shift) < MAX_TIMESTAMP - LOOP_THRESHOLD {
                return None;
            }
            shift += TIME_LOOP;
            wraps = 1;
        }
        Some((Evt2State { base_time: span.last + shift, full_shift: shift + span.loops as i64 * TIME_LOOP }, wraps))
    }

    /// A decoder of this one's configuration at `s`, with no counters and no carried bytes: it decodes one range.
    pub fn fork(&self, s: Evt2State) -> Self {
        Self { base_set: true, base_time: s.base_time, full_shift: s.full_shift, last_cd: i64::MIN, first_cd: None, cd_reset_before_first: false, carry: Carry::default(), counters: DecodeCounters::default(), epochs: self.epochs.clone(), ..*self }
    }

    /// Writes the CD events of `words` (whole words) into `rows`, each as [`Decoder::decode`] delivers it, counting
    /// what it counts (`bytes_in` included); `None` when the words do not hold exactly `rows.len()` such events, or
    /// hold a word the serial decoder would deliver as a mark or a clock restart (the rows are then never counted).
    pub fn fill_rows(&mut self, words: &[u8], rows: RowRange<'_>) -> Option<Filled> {
        let words = &words[..words.len() & !3];
        let (entry, previous) = (Evt2State { base_time: self.base_time, full_shift: self.full_shift }, self.last_cd);
        let (mut at, mut ok, n) = (0usize, true, rows.len());
        let (mut first, mut last, mut order) = (0i64, if previous == i64::MIN { entry.base_time } else { previous }, 0i64);
        let filled = rows.fill(|i| {
            let e = self.next_cd(words, &mut at, &mut ok).unwrap_or_else(|| {
                ok = false;
                (0, 0, 0, last)
            });
            order |= e.3.wrapping_sub(last);
            last = e.3;
            if i == 0 {
                first = e.3;
            }
            e
        });
        while at < words.len() {
            if self.next_cd(words, &mut at, &mut ok).is_some() {
                ok = false;
            }
        }
        if n > 0 {
            self.first_cd.get_or_insert(first);
            self.last_cd = last;
        }
        if order < 0 {
            let mut scan = self.fork(entry);
            let (mut at, mut ok, mut last, mut count) = (0, true, previous, 0);
            while let Some((_, _, _, t)) = scan.next_cd(words, &mut at, &mut ok) {
                count += (t < last) as u64;
                last = t;
            }
            self.counters.cd_time_regressions += count;
        }
        self.counters.bytes_in += words.len() as u64;
        ok.then_some(filled)
    }

    /// The next CD event of `words` from `*at` on (past it after the call), the words before it decoded as `run`
    /// decodes them; `ok` turns false at a word `run` would deliver as a mark or a clock restart.
    #[inline(always)]
    fn next_cd(&mut self, words: &[u8], at: &mut usize, ok: &mut bool) -> Option<(u16, u16, u8, i64)> {
        let (gw, gh, strict) = (self.geometry.width, self.geometry.height, self.strict_geometry);
        while let Some(b) = words.get(*at..*at + 4) {
            *at += 4;
            let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let ty = w >> 28;
            if ty <= 1 {
                let (x, y) = (cd_x(w), cd_y(w));
                if strict && (x >= gw || y >= gh) {
                    self.counters.out_of_range_words += 1;
                    self.counters.out_of_range_events += 1;
                    continue;
                }
                return Some((x, y, ty as u8, self.base_time + cd_dt(w)));
            }
            match ty {
                0x8 => {
                    let mut new = (((w & 0x0FFF_FFFF) as i64) << 6) + self.full_shift;
                    if new < self.base_time {
                        if self.base_time - new >= MAX_TIMESTAMP - LOOP_THRESHOLD {
                            self.full_shift += TIME_LOOP;
                            new += TIME_LOOP;
                            let loops = &mut self.counters.time_loops;
                            *loops += 1;
                        } else {
                            *ok = false;
                        }
                    }
                    self.base_time = new;
                }
                0xA | 0xE => *ok = false,
                0xF => {}
                _ => self.counters.reserved_words += 1,
            }
        }
        None
    }

    /// Gives back the bytes carried from the last `decode` (a word not yet complete, or an OTHERS word waiting for the
    /// next): as if they had not been handed to it, for a decode that reads them again. Returns how many.
    pub fn unread_carry(&mut self) -> usize {
        let n = self.carry.len;
        self.carry.len = 0;
        self.counters.bytes_in -= n as u64;
        n
    }

    /// Takes over the end of a range a [`fork`](Self::fork) decoded after the words this decoder decoded: its state,
    /// and its counters added to these.
    pub fn absorb(&mut self, range: &Evt2Decoder) {
        self.base_time = range.base_time;
        self.full_shift = range.full_shift;
        self.counters.add(&range.counters);
        if range.cd_reset_before_first {
            self.cd_reset_before_first |= self.first_cd.is_none();
            self.last_cd = i64::MIN;
        }
        if let Some(first) = range.first_cd {
            self.counters.cd_time_regressions += (first < self.last_cd) as u64;
            self.first_cd.get_or_insert(first);
            self.last_cd = range.last_cd;
        }
    }
}

impl Runner for Evt2Decoder {
    #[inline(always)]
    fn run<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) -> usize {
        let n = bytes.len() & !3;
        let rd = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let mut i = 0;
        if !self.base_set {
            while i < n {
                let w = rd(i);
                if w >> 28 == 0x8 {
                    let t = ((w & 0x0FFF_FFFF) as u64) << 6;
                    self.shift = if self.shift_enabled { t } else { 0 };
                    self.full_shift = -(self.shift as i64);
                    self.base_time = t as i64 + self.full_shift;
                    self.base_set = true; self.prefix.get_or_insert((self.counters.words_before_base, self.counters.events_before_base));
                    open_epoch(&mut self.epochs, false, self.base_time, sink);
                    break;
                }
                self.counters.words_before_base += 1;
                if w >> 29 == 0 {
                    self.counters.events_before_base += 1;
                }
                i += 4;
            }
            if !self.base_set {
                return i;
            }
        }
        let mut base = self.base_time;
        let (gw, gh, strict) = (self.geometry.width, self.geometry.height, self.strict_geometry);
        // Each word is one 4-byte load (`split_first_chunk`), without a bounds check. A sink that lends record slots
        // or column rows takes the runs of CD and forward TIME_HIGH words straight into them (`cd_run`); the words
        // that end a run, and every word for a sink that lends nothing, go the general way below.
        let mut rest = &bytes[i..n];
        let mut cooldown = usize::MAX;
        let mut gate = Gate::default();
        let keep_tail = sink.cd_slots_keep_tail();
        loop {
            // empty slots (a sink that breaks its promise of one) are taken as none: the word goes the general way
            if let Some(slots) = sink.cd_slots(LEND).filter(|s| !s.is_empty()) {
                let len = slots.len();
                let (j, ordered) = if keep_tail {
                    cd_run(&mut rest, &mut base, &mut self.last_cd, &mut self.first_cd, &mut self.counters.cd_time_regressions, self.full_shift, (gw, gh, strict), len, &mut cooldown, &mut gate, &mut Slots::<false>(slots))
                } else {
                    cd_run(&mut rest, &mut base, &mut self.last_cd, &mut self.first_cd, &mut self.counters.cd_time_regressions, self.full_shift, (gw, gh, strict), len, &mut cooldown, &mut gate, &mut Slots::<true>(slots))
                };
                unsafe { sink.cd_commit_written(j, ordered) };
                if j == len {
                    continue;
                }
            } else if let Some(mut sp) = sink.cd_spare(rest.len() / 4) {
                // each word is at most one event: the spare holds the rest of the slice
                let room = sp.room();
                cd_run(&mut rest, &mut base, &mut self.last_cd, &mut self.first_cd, &mut self.counters.cd_time_regressions, self.full_shift, (gw, gh, strict), room, &mut cooldown, &mut gate, &mut sp);
            }
            let Some((head, tail)) = rest.split_first_chunk::<4>() else { break };
            let w = u32::from_le_bytes(*head);
            let ty = w >> 28;
            if ty <= 1 {
                let x = ((w >> 11) & 0x7FF) as u16;
                let y = (w & 0x7FF) as u16;
                let t = base + ((w >> 22) & 0x3F) as i64;
                if strict && (x >= gw || y >= gh) {
                    self.counters.out_of_range_words += 1;
                    self.counters.out_of_range_events += 1;
                } else {
                    self.counters.cd_time_regressions += (t < self.last_cd) as u64;
                    self.last_cd = t;
                    self.first_cd.get_or_insert(t);
                    sink.cd(x, y, ty as u8, t);
                }
                rest = tail;
                continue;
            }
            if ty == 0x8 {
                let mut new = (((w & 0x0FFF_FFFF) as i64) << 6) + self.full_shift;
                if new < base {
                    if base - new >= MAX_TIMESTAMP - LOOP_THRESHOLD {
                        self.full_shift += TIME_LOOP;
                        new += TIME_LOOP;
                        self.counters.time_loops += 1;
                    } else {
                        self.counters.time_high_discrepancies += 1;
                        let raw = ((w & 0x0FFF_FFFF) as u64) << 6;
                        self.shift = if self.shift_enabled { raw } else { 0 };
                        self.full_shift = -(self.shift as i64);
                        new = raw as i64 + self.full_shift;
                        self.cd_reset_before_first |= self.first_cd.is_none();
                        self.last_cd = i64::MIN;
                        open_epoch(&mut self.epochs, true, new, sink);
                    }
                }
                base = new;
            } else if ty == 0xA {
                let t = base + ((w >> 22) & 0x3F) as i64;
                sink.trigger(t, ((w >> 8) & 0x1F) as u8, w & 1 == 1);
            } else if ty == 0xE {
                // The optional CONTINUED word must be here; otherwise carry the OTHERS word to the next call.
                let [_, _, _, _, c0, c1, c2, c3, tail2 @ ..] = rest else { break };
                let t = base + ((w >> 22) & 0x3F) as i64;
                let next = u32::from_le_bytes([*c0, *c1, *c2, *c3]);
                let payload = if next >> 28 == 0xF {
                    rest = tail2;
                    next & 0x0FFF_FFFF
                } else {
                    rest = tail;
                    0
                };
                sink.others(t, (w & 0xFFFF) as u16, payload);
                continue;
            } else if ty != 0xF {
                // 2-7, 9, B, C, D (IMU is not decoded). CONTINUED outside an OTHERS group is ignored, as in OpenEB.
                self.counters.reserved_words += 1;
            }
            rest = tail;
        }
        self.base_time = base;
        n - rest.len()
    }
    #[inline(always)]
    fn carry(&mut self) -> &mut Carry {
        &mut self.carry
    }
}

impl Decoder for Evt2Decoder {
    #[inline]
    fn decode<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) {
        self.counters.bytes_in += bytes.len() as u64;
        feed(self, bytes, sink);
    }
    fn finish<S: Sink>(&mut self, sink: &mut S) {
        self.counters.truncate(self.carry.len as u64, 4, 1);
        self.carry.len = 0;
        sink.flush();
    }
    fn counters(&self) -> &DecodeCounters {
        &self.counters
    }
    fn pending_bytes(&self) -> usize {
        self.carry.len
    }
    fn time_shift(&self) -> Option<u64> {
        self.base_set.then_some(self.shift)
    }
    fn epochs(&self) -> &Epochs {
        &self.epochs
    }
    fn format(&self) -> EvtFormat {
        EvtFormat::Evt2
    }
}

#[cfg(test)]
mod block_admission_tests {
    use super::block_admitted;
    #[test]
    fn today_evt2_four_word_admission_requires_types_geometry_capacity() {
        for room in 0..=8 {
            for all_cd in [false, true] {
                for in_geometry in [false, true] {
                    for strict in [false, true] {
                        assert_eq!(block_admitted(all_cd, in_geometry, strict, room),
                            room >= 4 && all_cd && (!strict || in_geometry), "EVT2_FOUR_WORD_ADMISSION_GUARDS");
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "alloc", any(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"), target_arch = "x86_64")))]
mod native_block_tests {
    use super::*;
    use unievent_core::SpareRows;
    use unievent_stream::{EventBatch, SoaSink};
    use core::sync::atomic::Ordering;

    struct Owner(usize);
    impl SpareRows for Owner {
        unsafe fn rows_pushed(&mut self, n: usize) { self.0 = n; }
    }
    fn probe(words: [u32; 4], strict: bool, room: usize) {
        let bytes: [u8; 16] = words.into_iter().flat_map(u32::to_le_bytes).collect::<alloc::vec::Vec<_>>().try_into().unwrap();
        let expected = room >= 4 && words.iter().all(|w| w >> 28 <= 1 && (!strict || (cd_x(*w) < 16 && cd_y(*w) < 16)));
        let (mut xs, mut ys, mut ps, mut ts) = ([999u16; 4], [999u16; 4], [255u8; 4], [-999i64; 4]);
        let mut owner = Owner(0);
        {
            // SAFETY: four distinct writable elements in each column, exclusively borrowed until drop.
            let mut sp = unsafe { CdSpare::new(xs.as_mut_ptr(), ys.as_mut_ptr(), ps.as_mut_ptr(), ts.as_mut_ptr(), room, &mut owner) };
            assert_eq!(sp.block(0, &bytes, 6400, (16, 16, strict), room, &mut { i64::MIN }, &mut false).is_ok(), expected);
            assert_eq!(sp.len(), if expected { 4 } else { 0 });
        }
        assert_eq!(owner.0, if expected { 4 } else { 0 });
        for i in 0..4 {
            if expected {
                assert_eq!((xs[i], ys[i], ps[i], ts[i]), (cd_x(words[i]), cd_y(words[i]), (words[i] >> 28) as u8, 6400 + cd_dt(words[i])));
            } else {
                assert_eq!((xs[i], ys[i], ps[i], ts[i]), (999, 999, 255, -999));
            }
        }
    }
    #[test]
    fn real_neon_reductions_and_column_output() {
        let clean = [0x00000802, 0x10401003, 0x0fc01804, 0x10802005];
        for strict in [false, true] {
            for room in 0..=4 {
                probe(clean, strict, room);
                for lane in 0..4 {
                    for ty in 0..16 {
                        let mut words = clean;
                        words[lane] = (ty << 28) | (words[lane] & 0x0fff_ffff);
                        probe(words, strict, room);
                    }
                    for anomaly in [(16 << 11) | 1, (1 << 11) | 16, (2047 << 11) | 2047] {
                        let mut words = clean;
                        words[lane] = 0x1fc0_0000 | anomaly;
                        probe(words, strict, room);
                    }
                }
            }
        }
    }
    /// Every column loan comes from the real SoaSink publication owner.
    struct Loan<'a> { sink: SoaSink<'a>, limit: usize }
    impl Sink for Loan<'_> {
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mask: u32) { self.sink.cd_vector(x, y, p, t, mask); }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.sink.cd(x, y, p, t); }
        fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> { self.sink.cd_spare(n.min(self.limit)) }
        fn trigger(&mut self, t: i64, id: u8, value: bool) { self.sink.trigger(t, id, value); }
        fn others(&mut self, t: i64, subtype: u16, payload: u32) { self.sink.others(t, subtype, payload); }
        fn clock_epoch(&mut self, epoch: unievent_core::ClockEpoch, t: i64) { self.sink.clock_epoch(epoch, t); }
        fn flush(&mut self) { self.sink.flush(); }
    }

    #[test]
    fn actual_neon_descents_count_exactly_at_lanes_blocks_loans_and_feeds() {
        for at in 0..24 {
            // A seed supplies history at the first body CD. Other cases isolate one descent in every lane.
            let seed = if at == 0 { 50 } else { 0 };
            let mut lows: alloc::vec::Vec<u32> = core::iter::once(seed).chain(1..=24).collect();
            if at > 0 { lows[at + 1] = 0; }
            for limit in [4, 5, 7, 8, 9, 17, usize::MAX] {
                for chunk in [usize::MAX, 32, 36, 33] {
                    for tb in [TimeBase::Absolute, TimeBase::FirstTimeHigh] {
                        let before = BLOCK_HITS.load(Ordering::Relaxed);
                        let words: alloc::vec::Vec<u32> = core::iter::once(0x8000_0064)
                            .chain(lows.iter().enumerate().map(|(i, dt)| ((i as u32 % 2) << 28) | (dt << 22) | (1 << 11) | 2)).collect();
                        let bytes: alloc::vec::Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
                        let mut d = Evt2Decoder::new().with_geometry(Geometry::new(16, 16)).with_time_base(tb);
                        let mut batch = EventBatch::new(Geometry::new(16, 16));
                        let mut seen = 0;
                        for feed in bytes.chunks(chunk) {
                            seen += feed.len();
                            d.decode(feed, &mut Loan { sink: SoaSink::new(&mut batch), limit });
                            let emitted = (seen / 4).saturating_sub(1);
                            let expected = lows[..emitted].windows(2).filter(|t| t[1] < t[0]).count() as u64;
                            assert_eq!(d.counters().cd_time_regressions, expected, "NATIVE_CD_DESCENTS_EXACT at={at} loan={limit} chunk={chunk} seen={seen}");
                            assert_eq!(batch.len(), emitted);
                        }
                        d.finish(&mut Loan { sink: SoaSink::new(&mut batch), limit });
                        assert_eq!(d.counters().cd_time_regressions, 1, "NATIVE_CD_DESCENTS_EXACT at={at} loan={limit} chunk={chunk}");
                        let shift = if tb == TimeBase::Absolute { 6400 } else { 0 };
                        for (i, &dt) in lows.iter().enumerate() {
                            assert_eq!((batch.x()[i], batch.y()[i], batch.p()[i], batch.t()[i]), (1, 2, (i % 2) as u8, shift + dt as i64));
                        }
                        assert!(BLOCK_HITS.load(Ordering::Relaxed) > before, "native descent decoder must exercise SIMD");
                    }
                }
            }
        }
    }

    #[test]
    fn actual_strict_soa_decoder_exercises_neon() {
        let before = BLOCK_HITS.load(Ordering::Relaxed);
        let words = [alloc::vec![0x8000_0064], (0..32u32).map(|i| ((i % 2) << 28) | ((i % 64) << 22) | ((i % 16) << 11) | (i % 16)).collect()].concat();
        let bytes: alloc::vec::Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut d = Evt2Decoder::new().with_geometry(Geometry::new(16, 16));
        let mut batch = EventBatch::new(Geometry::new(16, 16));
        d.decode(&bytes, &mut SoaSink::new(&mut batch));
        let hits = BLOCK_HITS.load(Ordering::Relaxed) - before;
        assert!(hits >= 1, "actual strict SoaSink decode must enter the SIMD writer");
        assert_eq!(batch.len(), 32);
    }
}

#[cfg(test)]
mod block_history_tests {
    use super::block_cd_history;

    #[test]
    fn today_evt2_block_history_flags_descents_and_keeps_immediate_predecessor() {
        for ts in [[100, 101, 102, 103], [100, 99, 102, 103], [100, 101, 99, 103],
                   [100, 101, 102, 99], [100, 100, 100, 100], [103, 102, 101, 100]] {
            for previous in [i64::MIN, 99, 100, 101, 104] {
                for incoming in [false, true] {
                    let interior = ts.windows(2).any(|t| t[1] < t[0]);
                    let expected = incoming || interior || ts[0] < previous;
                    let (mut last, mut back) = (previous, incoming);
                    block_cd_history(&mut last, &mut back, ts, interior);
                    assert_eq!(back, expected, "EVT2_BLOCK_CD_HISTORY_MUST_FLAG_DESCENTS");
                    assert_eq!(last, ts[3], "EVT2_BLOCK_CD_HISTORY_MUST_KEEP_LAST");
                }
            }
        }
        // A second block compares with the last CD, including recovery below the earlier maximum.
        let (mut last, mut back) = (i64::MIN, false);
        block_cd_history(&mut last, &mut back, [103, 102, 101, 100], true);
        back = false;
        block_cd_history(&mut last, &mut back, [101, 102, 103, 104], false);
        assert!(!back, "EVT2_BLOCK_CD_HISTORY_MUST_USE_IMMEDIATE_PREDECESSOR");
    }
}

#[cfg(all(test, feature = "alloc", any(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"), target_arch = "x86_64")))]
mod simd_ledger_tests {
    use super::*;
    use alloc::vec::Vec;
    use core::sync::atomic::Ordering;
    use unievent_stream::{EventBatch, SoaSink};

    type Ev = (u16, u16, u8, i64);

    fn model(words: &[u32], strict: bool) -> (Vec<Ev>, u64) {
        let (mut base, mut prev, mut out, mut count) = (0i64, None, Vec::new(), 0);
        for &w in words {
            match w >> 28 {
                0 | 1 if strict && (cd_x(w) >= 16 || cd_y(w) >= 16) => {}
                0 | 1 => {
                    let t = base + cd_dt(w);
                    count += prev.is_some_and(|p| t < p) as u64;
                    prev = Some(t);
                    out.push((cd_x(w), cd_y(w), (w >> 28) as u8, t));
                }
                0xF => {}
                _ => {
                    let new = ((w & 0x0FFF_FFFF) as i64) << 6;
                    if new < base { prev = None; }
                    base = new;
                }
            }
        }
        (out, count)
    }

    struct Scalar(Vec<Ev>);
    impl Sink for Scalar {
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mask: u32) {
            (0..32).filter(|i| mask >> i & 1 == 1).for_each(|i| self.0.push((x + i, y, p, t)));
        }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.0.push((x, y, p, t)); }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    struct Loan<'a> { sink: SoaSink<'a>, limit: usize }
    impl Sink for Loan<'_> {
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mask: u32) { self.sink.cd_vector(x, y, p, t, mask); }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.sink.cd(x, y, p, t); }
        fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> { self.sink.cd_spare(n.min(self.limit)) }
        fn trigger(&mut self, t: i64, id: u8, value: bool) { self.sink.trigger(t, id, value); }
        fn others(&mut self, t: i64, subtype: u16, payload: u32) { self.sink.others(t, subtype, payload); }
        fn clock_epoch(&mut self, epoch: unievent_core::ClockEpoch, t: i64) { self.sink.clock_epoch(epoch, t); }
        fn flush(&mut self) { self.sink.flush(); }
    }

    fn decoder(strict: bool) -> Evt2Decoder {
        let d = Evt2Decoder::new().with_time_base(TimeBase::Absolute);
        if strict { d.with_geometry(Geometry::new(16, 16)) } else { d }
    }

    fn check(words: &[u32], strict: bool, chunk: usize, limit: usize, case: &str) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (events, count) = model(words, strict);
        let blocks = chunk >= 64 && limit >= 8 && words.windows(24).any(|r| r.iter().all(|&w| w >> 28 <= 1 && (!strict || (cd_x(w) < 16 && cd_y(w) < 16))));
        let mut d = decoder(strict);
        let mut scalar = Scalar(Vec::new());
        bytes.chunks(chunk).for_each(|c| d.decode(c, &mut scalar));
        assert_eq!((&scalar.0, d.counters().cd_time_regressions), (&events, count), "SCALAR_LEDGER {case}");

        let before = BLOCK_HITS.load(Ordering::Relaxed);
        let mut d = decoder(strict);
        let mut batch = EventBatch::new(Geometry::new(2048, 2048));
        bytes.chunks(chunk).for_each(|c| d.decode(c, &mut Loan { sink: SoaSink::new(&mut batch), limit }));
        let cols: Vec<Ev> = (0..batch.len()).map(|i| (batch.x()[i], batch.y()[i], batch.p()[i], batch.t()[i])).collect();
        assert_eq!((&cols, d.counters().cd_time_regressions), (&events, count), "SIMD_COLUMN_LEDGER_MATCHES_SCALAR {case}");
        assert!(!blocks || BLOCK_HITS.load(Ordering::Relaxed) > before, "column decoder must exercise SIMD {case}");

        #[cfg(target_arch = "x86_64")]
        {
            let before = BLOCK_HITS.load(Ordering::Relaxed);
            let mut d = decoder(strict);
            let mut recs = Vec::new();
            {
                let buf = alloc::vec![EventCD::default(); 32 + limit.min(4096)];
                let mut aos = unievent_core::sink::AosBatch::with_buffer(|ev: &[EventCD]| recs.extend(ev.iter().map(|e| (e.x, e.y, e.p as u8, e.t))), buf);
                bytes.chunks(chunk).for_each(|c| d.decode(c, &mut aos));
                d.finish(&mut aos);
            }
            assert_eq!((&recs, d.counters().cd_time_regressions), (&events, count), "SIMD_RECORD_LEDGER_MATCHES_SCALAR {case}");
            assert!(!blocks || BLOCK_HITS.load(Ordering::Relaxed) > before, "x86 record decoder must exercise SIMD {case}");
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    fn cd(p: u32, dt: u32, x: u32, y: u32) -> u32 { (p << 28) | (dt << 22) | (x << 11) | y }

    #[test]
    fn today_simd_and_scalar_evt2_ledgers_agree_on_planted_descents_at_every_block_offset() {
        for lead in 1..=4 {
            for at in 0..13u32 {
                for across in [false, true] {
                    let mut words: Vec<u32> = (0..lead).map(|_| 0x8000_0064).collect();
                    if at == 0 { words.push(cd(0, 40, 1, 1)); }
                    for k in 0..40u32 {
                        if across && k == at { words.push(0x8000_0064); }
                        let dt = if k != at { k + 1 } else if k == 0 { 0 } else { k - 1 };
                        words.push(cd(k % 2, dt, k % 16, 3));
                    }
                    for strict in [false, true] {
                        for (chunk, limit) in [(usize::MAX, usize::MAX), (36, 7), (33, 5), (64, 4), (4, usize::MAX), (52, 9)] {
                            check(&words, strict, chunk, limit, &alloc::format!("lead={lead} at={at} across={across} strict={strict} chunk={chunk} limit={limit}"));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn today_simd_and_scalar_evt2_ledgers_agree_on_random_streams() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for case in 0..600 {
            let (mut th, mut dt) = (100u32, 0u32);
            let mut words = alloc::vec![0x8000_0000 | th];
            let rate = if case % 3 == 0 { 12 } else { 2 };
            for _ in 0..(8 + rng.next(400)) {
                match rng.next(32) {
                    k if k < rate => {
                        let step = match rng.next(64) { 0 => (1 << 25) + rng.next(4) as u32, 1 if th > 200 => 0u32.wrapping_sub(1 + rng.next(100) as u32), _ => rng.next(3) as u32 };
                        th = th.wrapping_add(step) & 0x0FFF_FFFF;
                        if step > 0 { dt = rng.next(8) as u32; }
                        words.push(0x8000_0000 | th);
                    }
                    k if k < rate + 2 => {
                        dt = dt.saturating_sub(1 + rng.next(6) as u32);
                        words.push(cd(rng.next(2) as u32, dt, rng.next(16) as u32, rng.next(16) as u32));
                    }
                    k if k == rate + 2 => words.push(cd(1, rng.next(64) as u32, 16 + rng.next(8) as u32, rng.next(16) as u32)),
                    _ => {
                        dt = (dt + rng.next(3) as u32).min(63);
                        words.push(cd(rng.next(2) as u32, dt, rng.next(16) as u32, rng.next(16) as u32));
                    }
                }
            }
            for strict in [false, true] {
                let chunk = [usize::MAX, 4 * (1 + rng.next(40) as usize), 1 + rng.next(97) as usize][rng.next(3) as usize];
                let limit = [usize::MAX, 4 + rng.next(30) as usize][rng.next(2) as usize];
                check(&words, strict, chunk, limit, &alloc::format!("random case={case} strict={strict} chunk={chunk} limit={limit}"));
            }
        }
    }

    #[test]
    fn today_refused_evt2_blocks_hand_their_runs_to_the_plain_loop_with_the_same_ledger() {
        let (before, blocks_before) = (PLAIN_RUNS.load(Ordering::Relaxed), BLOCK_HITS.load(Ordering::Relaxed));
        let mut words = alloc::vec![0x8000_0064u32];
        for k in 0..600u32 {
            words.push(0x8000_0064 + k / 3);
            for i in 0..3u32 {
                let dt = if k >= 300 && (k + i) % 7 == 0 { 1 } else { 10 + i * 5 };
                words.push(cd((k + i) % 2, dt, (k * 3 + i) % 16, i));
            }
            if k % 5 == 0 {
                words.push(0xF000_0000 | k);
            }
        }
        for strict in [false, true] {
            for (chunk, limit) in [(usize::MAX, usize::MAX), (4096, 4096), (36, 7), (52, 9), (4, usize::MAX)] {
                check(&words, strict, chunk, limit, &alloc::format!("plain strict={strict} chunk={chunk} limit={limit}"));
            }
        }
        if cfg!(target_arch = "x86_64") {
            assert!(PLAIN_RUNS.load(Ordering::Relaxed) > before, "EVT2_REFUSED_BLOCKS_MUST_FALL_BACK_TO_THE_PLAIN_LOOP");
        } else {
            assert!(BLOCK_HITS.load(Ordering::Relaxed) > blocks_before && PLAIN_RUNS.load(Ordering::Relaxed) == before, "EVT2_NEON_MUST_DECODE_BLOCKS_WITHOUT_THE_X86_64_PLAIN_LOOP");
        }
    }

    #[test]
    fn today_plain_evt2_runs_count_every_descent() {
        let words = [cd(0, 10, 1, 1), cd(0, 5, 2, 1), cd(1, 7, 3, 1), 0x8000_0064, cd(0, 3, 4, 1), cd(0, 2, 5, 1)];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (mut rest, mut base, mut previous, mut first, mut regressions, mut cooldown) = (&bytes[..], 0x64i64 << 6, i64::MIN, None, 0u64, usize::MAX);
        let mut slots = alloc::vec![EventCD::default(); 8];
        let mut gate = Gate::default();
        gate.plain = 1 << 20;
        let (j, ordered) = cd_run(&mut rest, &mut base, &mut previous, &mut first, &mut regressions, 0, (16, 16, false), 8, &mut cooldown, &mut gate, &mut Slots::<true>(&mut slots));
        assert_eq!((j, regressions, ordered), (5, 3, false), "PLAIN_RUN_MUST_COUNT_EVERY_DESCENT");
    }

    #[cfg(target_arch = "x86_64")]
    fn sparse(rng: &mut Rng, len: usize, jumps: bool) -> Vec<u32> {
        let (mut th, mut dt) = (100u32, 0u32);
        let mut words = alloc::vec![0x8000_0000 | th];
        for _ in 0..len {
            match rng.next(100) {
                k if k < 28 => {
                    let step = match rng.next(200) {
                        0 if jumps && th < 1 << 26 => (1 << 26) + rng.next(1 << 20) as u32,
                        1 if th > 120 => 0u32.wrapping_sub(1 + rng.next(20) as u32),
                        k if k < 120 => 0,
                        _ => 1,
                    };
                    th = th.wrapping_add(step) & 0x0FFF_FFFF;
                    if step > 0 {
                        dt = rng.next(8) as u32;
                    }
                    words.push(0x8000_0000 | th);
                }
                k if k < 32 => words.push(0xF000_0000 | rng.next(1 << 28) as u32),
                k if k < 34 => {
                    dt = dt.saturating_sub(1 + rng.next(6) as u32);
                    words.push(cd(rng.next(2) as u32, dt, rng.next(16) as u32, rng.next(16) as u32));
                }
                34 => words.push(cd(1, rng.next(64) as u32, 16 + rng.next(8) as u32, rng.next(16) as u32)),
                _ => {
                    dt = (dt + rng.next(3) as u32).min(63);
                    words.push(cd(rng.next(2) as u32, dt, rng.next(16) as u32, rng.next(16) as u32));
                }
            }
        }
        words
    }

    #[cfg(target_arch = "x86_64")]
    fn hits() -> (usize, usize) {
        (wide::WIDE_HITS.with(|c| c.get()), wide::WIDE512_HITS.with(|c| c.get()))
    }

    #[cfg(target_arch = "x86_64")]
    fn on_every_width(mut f: impl FnMut()) {
        wide::NO_AVX2.with(|c| c.set(true));
        let plain = hits();
        f();
        assert_eq!(hits(), plain, "NO_AVX2_MUST_LEAVE_THE_PLAIN_LOOP_ALONE");
        wide::NO_AVX2.with(|c| c.set(false));
        let (before, before512) = hits();
        for off in [true, false] {
            wide::NO_512.with(|c| c.set(off));
            f();
        }
        assert!(!wide::usable() || hits().0 > before, "WIDE_EVT2_RUNS_MUST_DECODE_SPARSE_STREAMS");
        assert!(!wide::usable512() || hits().1 > before512, "WIDE512_EVT2_RUNS_MUST_DECODE_SPARSE_STREAMS");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn today_wide_evt2_runs_are_usable_wherever_cpuid_reports_them() {
        extern crate std;
        let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt");
        let avx512 = avx2 && std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vl");
        assert_eq!(wide::usable(), avx2, "WIDE_EVT2_MUST_BE_USABLE_WHERE_CPUID_REPORTS_AVX2");
        assert_eq!(wide::usable512(), avx512, "WIDE512_EVT2_MUST_BE_USABLE_WHERE_CPUID_REPORTS_AVX512");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn today_wide_evt2_runs_match_the_model_on_sparse_streams() {
        on_every_width(|| {
            let mut rng = Rng(0x5DEE_CE66_D1CE_4E5B);
            for case in 0..300 {
                let len = 64 + rng.next(900) as usize;
                let words = sparse(&mut rng, len, case % 3 == 0);
                for strict in [false, true] {
                    let chunk = [usize::MAX, 4 * (1 + rng.next(300) as usize), 1 + rng.next(997) as usize][rng.next(3) as usize];
                    let limit = [usize::MAX, 8 + rng.next(60) as usize, 4096][rng.next(3) as usize];
                    check(&words, strict, chunk, limit, &alloc::format!("WIDE_EVT2_LEDGER_MATCHES_MODEL case={case} strict={strict} chunk={chunk} limit={limit}"));
                }
            }
        });
    }

    #[cfg(target_arch = "x86_64")]
    struct Kept { rows: Vec<EventCD>, n: usize, lent: usize }
    #[cfg(target_arch = "x86_64")]
    impl Sink for Kept {
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mut mask: u32) {
            while mask != 0 {
                self.cd(x + mask.trailing_zeros() as u16, y, p, t);
                mask &= mask - 1;
            }
        }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
            unievent_core::put_cd(&mut self.rows[self.n], x, y, p, t);
            self.n += 1;
        }
        fn cd_slots(&mut self, k: usize) -> Option<&mut [EventCD]> {
            self.lent = (self.rows.len() - self.n).min(k);
            (self.lent > 0).then(|| &mut self.rows[self.n..self.n + self.lent])
        }
        fn cd_commit(&mut self, k: usize) {
            assert!(k <= self.lent);
            self.n += k;
        }
        unsafe fn cd_commit_written(&mut self, k: usize, _: bool) { self.cd_commit(k) }
        fn cd_slots_keep_tail(&self) -> bool { true }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn today_wide_evt2_keeps_the_rows_a_keep_tail_sink_did_not_commit() {
        let sentinel = EventCD { x: 7, y: 7, p: 7, t: 7 };
        let mut bad = Vec::new();
        for (no_avx2, no_512, suffix) in [true, false].into_iter().flat_map(|a| [true, false].into_iter().flat_map(move |b| [64usize, 4096].map(|s| (a, b, s)))) {
            wide::NO_AVX2.with(|c| c.set(no_avx2));
            wide::NO_512.with(|c| c.set(no_512));
            let mut words = alloc::vec![0x8000_0064u32, cd(1, 5, 3, 4)];
            words.extend((0..suffix).map(|i| if i % 9 == 8 { cd(0, 6, 2, 2) } else { 0x8000_0064 }));
            let (events, _) = model(&words, false);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut sink = Kept { rows: alloc::vec![sentinel; events.len() + 4096], n: 0, lent: 0 };
            let mut d = decoder(false);
            d.decode(&bytes, &mut sink);
            d.finish(&mut sink);
            let got: Vec<Ev> = sink.rows[..sink.n].iter().map(|e| (e.x, e.y, e.p as u8, e.t)).collect();
            if got != events || sink.rows[sink.n..].iter().any(|r| *r != sentinel) {
                bad.push((no_avx2, no_512, suffix, sink.n, events.len(), sink.rows[sink.n..].iter().filter(|r| **r != sentinel).count()));
            }
        }
        wide::NO_AVX2.with(|c| c.set(false));
        wide::NO_512.with(|c| c.set(false));
        assert!(bad.is_empty(), "EVT2_WIDE_MUST_KEEP_UNCOMMITTED_ROWS: (no AVX2, no AVX-512, suffix, committed, expected, rows changed past the count) {bad:?}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn today_wide_evt2_counts_a_planted_descent_at_every_lane() {
        on_every_width(|| for at in 0..48u32 {
            for step in [0u32, 1] {
                let mut words = alloc::vec![0x8000_0064u32];
                let (mut th, mut k) = (0x64u32, 0u32);
                for i in 0..900u32 {
                    if i % 3 == 2 {
                        th += step * (i % 2);
                        words.push(0x8000_0000 | th);
                        continue;
                    }
                    k += 1;
                    words.push(cd(k % 2, if k == 400 + at { 0 } else { 30 }, k % 16, 5));
                }
                let (_, count) = model(&words, false);
                assert!(step == 1 || count == 1, "planted descent is a descent");
                for (chunk, limit) in [(usize::MAX, usize::MAX), (4096, 4096), (1 << 20, 64), (100, usize::MAX)] {
                    check(&words, false, chunk, limit, &alloc::format!("WIDE_EVT2_DESCENT_AT_EVERY_LANE at={at} step={step} chunk={chunk} limit={limit}"));
                }
            }
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn today_wide_evt2_backs_off_a_stream_it_refuses() {
        let mut words = alloc::vec![0x8000_0064u32];
        for k in 0..4000u32 {
            words.push(cd(k % 2, 9, if k % 2 == 0 { 20 } else { 3 }, 4));
            if k % 3 == 0 {
                words.push(0x8000_0064);
            }
        }
        for off in [true, false] {
            wide::NO_512.with(|c| c.set(off));
            for (chunk, limit) in [(usize::MAX, usize::MAX), (4096, 4096), (37, 9)] {
                check(&words, true, chunk, limit, &alloc::format!("WIDE_EVT2_REFUSED_STREAM chunk={chunk} limit={limit}"));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn today_wide_evt2_writes_only_the_slots_lent_and_keeps_committed_rows() {
        const POISON: EventCD = EventCD { x: 0xDEAD, y: 0xBEEF, p: 0x5A5A, t: 0x5A5A_5A5A_5A5A_5A5A };
        const GUARD: usize = 64;
        struct Ring {
            buf: Vec<EventCD>,
            len: usize,
            lent: usize,
            loans: usize,
            kept: Vec<EventCD>,
            events: Vec<Ev>,
        }
        impl Sink for Ring {
            fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mask: u32) {
                (0..32).filter(|i| mask >> i & 1 == 1).for_each(|i| self.events.push((x + i, y, p, t)));
            }
            fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.events.push((x, y, p, t)); }
            fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
                self.loans += 1;
                self.lent = n.min(1 + self.loans * 7 % 48);
                self.buf.truncate(self.len);
                self.buf.resize(self.len + self.lent + GUARD, POISON);
                Some(&mut self.buf[self.len..self.len + self.lent])
            }
            fn cd_commit(&mut self, k: usize) {
                let past = self.buf[self.len + self.lent..].iter().filter(|e| **e != POISON).count();
                assert_eq!(past, 0, "WIDE_EVT2_MUST_NOT_WRITE_PAST_THE_SLOTS_LENT");
                assert!(self.buf[..self.len] == self.kept[..], "WIDE_EVT2_MUST_KEEP_COMMITTED_ROWS");
                let rows = &self.buf[self.len..self.len + k];
                self.kept.extend_from_slice(rows);
                self.events.extend(rows.iter().map(|e| (e.x, e.y, e.p as u8, e.t)));
                self.len += k;
            }
            fn trigger(&mut self, _: i64, _: u8, _: bool) {}
            fn others(&mut self, _: i64, _: u16, _: u32) {}
            fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
            fn flush(&mut self) {}
        }
        on_every_width(|| {
            let mut rng = Rng(0x0DDB_A11C_AFE5_EED5);
            for _ in 0..50 {
                let words = sparse(&mut rng, 900, false);
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let mut sink = Ring { buf: Vec::new(), len: 0, lent: 0, loans: 0, kept: Vec::new(), events: Vec::new() };
                decoder(false).decode(&bytes, &mut sink);
                assert_eq!(sink.events, model(&words, false).0, "WIDE_EVT2_RING_EVENTS_MATCH_THE_MODEL");
            }
        });
    }

    struct Witness {
        slots: Vec<EventCD>,
        ts: Vec<i64>,
        ordered: usize,
        unordered: usize,
    }
    impl Sink for Witness {
        fn cd_vector(&mut self, _: u16, _: u16, _: u8, t: i64, mask: u32) { (0..mask.count_ones()).for_each(|_| self.ts.push(t)); }
        fn cd(&mut self, _: u16, _: u16, _: u8, t: i64) { self.ts.push(t); }
        fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
            self.slots.clear();
            self.slots.resize(n.min(48), EventCD::default());
            Some(&mut self.slots[..])
        }
        fn cd_commit(&mut self, k: usize) {
            self.unordered += 1;
            self.ts.extend(self.slots[..k].iter().map(|e| e.t));
        }
        unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
            let rows = &self.slots[..k];
            if ordered {
                assert!(rows.windows(2).all(|w| w[0].t <= w[1].t), "ORDERED_COMMIT_MUST_NOT_DESCEND");
                self.ordered += 1;
            } else {
                self.unordered += 1;
            }
            self.ts.extend(rows.iter().map(|e| e.t));
        }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    #[test]
    fn today_evt2_record_commits_are_flagged_ordered_only_without_descents() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let mut w = Witness { slots: Vec::new(), ts: Vec::new(), ordered: 0, unordered: 0 };
        for _ in 0..200 {
            let (mut th, mut dt) = (100u32, 0u32);
            let mut words = alloc::vec![0x8000_0000 | th];
            for _ in 0..(8 + rng.next(300)) {
                match rng.next(16) {
                    0 => {
                        th += 1 + rng.next(2) as u32;
                        dt = rng.next(8) as u32;
                        words.push(0x8000_0000 | th);
                    }
                    1 => {
                        dt = dt.saturating_sub(1 + rng.next(6) as u32);
                        words.push(cd(1, dt, rng.next(16) as u32, rng.next(16) as u32));
                    }
                    _ => {
                        dt = (dt + rng.next(3) as u32).min(63);
                        words.push(cd(rng.next(2) as u32, dt, rng.next(16) as u32, rng.next(16) as u32));
                    }
                }
            }
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let (events, _) = model(&words, false);
            w.ts.clear();
            decoder(false).decode(&bytes, &mut w);
            assert_eq!(w.ts, events.iter().map(|e| e.3).collect::<Vec<_>>(), "EVT2_WITNESS_EVENTS");
        }
        assert!(w.ordered > 0 && w.unordered > 0, "both kinds of commit: {} ordered, {} not", w.ordered, w.unordered);
    }
}
