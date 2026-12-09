/* unievent-lz4: LZ4 1.10's block decoder (lz4.c here, BSD 2-Clause, see LICENSE) with every LZ4 function internal to
 * this file, and one entry point: LZ4_decompress_safe_usingDict for a dictionary that lies just below `dst`, which
 * also gives the number of matches with offset 0 it decoded. */
#define LZ4LIB_VISIBILITY static
/* the few functions lz4.c defines with external linkage outside its header, renamed so that no symbol meets
 * another LZ4 copy's */
#define LZ4_compress_destSize_extState event_vision_sdk_lz4_internal_compress_destSize_extState
#define LZ4_compress_fast_extState_fastReset event_vision_sdk_lz4_internal_compress_fast_extState_fastReset
#define LZ4_compress_forceExtDict event_vision_sdk_lz4_internal_compress_forceExtDict
#define LZ4_decompress_safe_forceExtDict event_vision_sdk_lz4_internal_decompress_safe_forceExtDict
#define LZ4_decompress_safe_partial_forceExtDict event_vision_sdk_lz4_internal_decompress_safe_partial_forceExtDict
#define LZ4_loadDict_internal event_vision_sdk_lz4_internal_loadDict_internal
#include "lz4.c"

/* LZ4_decompress_safe_usingDict(src, dst, src_size, dst_capacity, dst - dict_size, dict_size), the dispatch it makes
 * for a dictionary right below dst, with *zero_offsets the matches with offset 0 of a block it decodes (0 when it
 * refuses one). */
int event_vision_sdk_lz4_decode(const char* src, char* dst, int src_size, int dst_capacity, int dict_size, size_t* zero_offsets)
{
    *zero_offsets = 0;
    if (dict_size <= 0)
        return LZ4_decompress_generic_ue(src, dst, src_size, dst_capacity, decode_full_block, noDict, (BYTE*)dst, NULL, 0, zero_offsets);
    if (dict_size >= 64 KB - 1)
        return LZ4_decompress_generic_ue(src, dst, src_size, dst_capacity, decode_full_block, withPrefix64k, (BYTE*)dst - 64 KB, NULL, 0, zero_offsets);
    return LZ4_decompress_generic_ue(src, dst, src_size, dst_capacity, decode_full_block, noDict, (BYTE*)dst - dict_size, NULL, 0, zero_offsets);
}

#include <stdint.h>
#include <string.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define UE_DV_X86 1
#endif

static unsigned ue_dv_scan_scalar(const uint8_t* r, size_t n, uint32_t kk, int64_t prev)
{
    uint32_t signs = 0, flags = 0;
    uint64_t pols = 0;
    unsigned unordered = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t t;
        uint64_t v;
        memcpy(&t, r + 16 * i, 8);
        memcpy(&v, r + 16 * i + 8, 8);
        signs |= (uint32_t)v;
        flags |= (uint32_t)v + kk;
        pols |= v;
        unordered |= t < prev;
        prev = t;
    }
    return ((signs & 0x80008000u) ? 1u : 0u) | (((flags & 0x80008000u) || (pols & 0xFE00000000ull)) ? 2u : 0u) | (unordered ? 4u : 0u);
}

static void ue_dv_write_scalar(const uint8_t* r, size_t n, uint8_t* d)
{
    for (size_t i = 0; i < n; i++) {
        uint64_t t, v, w;
        memcpy(&t, r + 16 * i, 8);
        memcpy(&v, r + 16 * i + 8, 8);
        w = (v & 0xFFFFFFFFull) | ((uint64_t)(((v >> 32) & 0xFF) != 0) << 32);
        memcpy(d + 16 * i, &w, 8);
        memcpy(d + 16 * i + 8, &t, 8);
    }
}

#ifdef UE_DV_X86
__attribute__((target("avx512f,avx512bw")))
static unsigned ue_dv_scan_512(const uint8_t* r, size_t n, uint32_t kk, int64_t prev)
{
    const __m512i kv = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)kk, 0));
    const __m512i sm = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)0x80008000u, 0));
    const __m512i fm = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)0x80008000u, 0xFE));
    const __m512i idx = _mm512_setr_epi64(6, 0, 8, 0, 10, 0, 12, 0);
    __m512i sa = _mm512_setzero_si512(), fa = _mm512_setzero_si512();
    __m512i pv = _mm512_set1_epi64(prev);
    __mmask8 bad = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m512i a = _mm512_loadu_si512((const void*)(r + 16 * i));
        sa = _mm512_or_si512(sa, a);
        fa = _mm512_or_si512(fa, _mm512_add_epi32(a, kv));
        bad |= _mm512_mask_cmplt_epi64_mask(0x55, a, _mm512_permutex2var_epi64(pv, idx, a));
        pv = a;
    }
    unsigned bits = 0;
    if (_mm512_test_epi32_mask(sa, sm)) bits |= 1;
    if (_mm512_test_epi32_mask(_mm512_or_si512(fa, _mm512_and_si512(sa, _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, 0, 0xFE)))), fm)) bits |= 2;
    if (bad) bits |= 4;
    if (i < n) {
        if (i) memcpy(&prev, r + 16 * (i - 1), 8);
        bits |= ue_dv_scan_scalar(r + 16 * i, n - i, kk, prev);
    }
    return bits;
}

__attribute__((target("avx512f,avx512bw")))
static void ue_dv_write_512(const uint8_t* r, size_t n, uint8_t* d)
{
    const __m512i shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(8, 9, 10, 11, 12, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7));
    const __m512i one = _mm512_broadcast_i32x4(_mm_setr_epi16(-1, -1, 1, 0, -1, -1, -1, -1));
    size_t i = 0;
    while (i < n && ((uintptr_t)(d + 16 * i) & 63)) {
        ue_dv_write_scalar(r + 16 * i, 1, d + 16 * i);
        i++;
    }
    for (; i + 4 <= n; i += 4) {
        __m512i a = _mm512_loadu_si512((const void*)(r + 16 * i));
        _mm512_stream_si512((void*)(d + 16 * i), _mm512_min_epu16(_mm512_shuffle_epi8(a, shuf), one));
    }
    _mm_sfence();
    if (i < n) ue_dv_write_scalar(r + 16 * i, n - i, d + 16 * i);
}

static int ue_dv_512(void)
{
    static int have = -1;
    if (have < 0) {
        __builtin_cpu_init();
        have = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    }
    return have;
}
#endif

#ifdef UE_DV_X86
__attribute__((target("avx512f,avx512bw")))
static unsigned ue_dv_scan_write_512(const uint8_t* r, size_t n, uint32_t kk, uint8_t* d)
{
    const __m512i shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(8, 9, 10, 11, 12, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7));
    const __m512i one = _mm512_broadcast_i32x4(_mm_setr_epi16(-1, -1, 1, 0, -1, -1, -1, -1));
    const __m512i kv = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)kk, 0));
    const __m512i sm = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)0x80008000u, 0));
    const __m512i fm = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)0x80008000u, 0xFE));
    const __m512i pm = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, 0, 0xFE));
    const __m512i idx = _mm512_setr_epi64(6, 0, 8, 0, 10, 0, 12, 0);
    __m512i sa = _mm512_setzero_si512(), fa = _mm512_setzero_si512();
    unsigned bits = 0;
    int64_t prev = INT64_MIN;
    size_t i = 0;
    while (i < n && ((uintptr_t)(d + 16 * i) & 63)) i++;
    if (i) {
        bits |= ue_dv_scan_scalar(r, i, kk, prev);
        ue_dv_write_scalar(r, i, d);
        memcpy(&prev, r + 16 * (i - 1), 8);
    }
    __m512i pv = _mm512_set1_epi64(prev);
    __mmask8 bad = 0;
    for (; i + 4 <= n; i += 4) {
        __m512i a = _mm512_loadu_si512((const void*)(r + 16 * i));
        sa = _mm512_or_si512(sa, a);
        fa = _mm512_or_si512(fa, _mm512_add_epi32(a, kv));
        bad |= _mm512_mask_cmplt_epi64_mask(0x55, a, _mm512_permutex2var_epi64(pv, idx, a));
        pv = a;
        _mm512_stream_si512((void*)(d + 16 * i), _mm512_min_epu16(_mm512_shuffle_epi8(a, shuf), one));
    }
    _mm_sfence();
    if (_mm512_test_epi32_mask(sa, sm)) bits |= 1;
    if (_mm512_test_epi32_mask(_mm512_or_si512(fa, _mm512_and_si512(sa, pm)), fm)) bits |= 2;
    if (bad) bits |= 4;
    if (i < n) {
        if (i) memcpy(&prev, r + 16 * (i - 1), 8);
        bits |= ue_dv_scan_scalar(r + 16 * i, n - i, kk, prev);
        ue_dv_write_scalar(r + 16 * i, n - i, d + 16 * i);
    }
    return bits;
}
#endif

unsigned event_vision_sdk_dv_scan_write(const uint8_t* r, size_t n, uint32_t kk, uint8_t* d)
{
#ifdef UE_DV_X86
    if (ue_dv_512()) return ue_dv_scan_write_512(r, n, kk, d);
#endif
    unsigned bits = ue_dv_scan_scalar(r, n, kk, INT64_MIN);
    ue_dv_write_scalar(r, n, d);
    return bits;
}

unsigned event_vision_sdk_dv_scan(const uint8_t* r, size_t n, uint32_t kk)
{
#ifdef UE_DV_X86
    if (ue_dv_512()) return ue_dv_scan_512(r, n, kk, INT64_MIN);
#endif
    return ue_dv_scan_scalar(r, n, kk, INT64_MIN);
}

void event_vision_sdk_dv_write(const uint8_t* r, size_t n, uint8_t* d)
{
#ifdef UE_DV_X86
    if (ue_dv_512()) { ue_dv_write_512(r, n, d); return; }
#endif
    ue_dv_write_scalar(r, n, d);
}

typedef struct { const uint8_t* src; uint32_t len; uint32_t raw; } ue_blk;
typedef struct { const ue_blk* blk; size_t nblk; size_t max; size_t linked; uint8_t* out; int64_t len; uint64_t zeros; } ue_job;
typedef struct { const uint8_t *ip, *ilim, *iend; uint8_t *op, *olim, *oend, *low, *base, *bstart; ue_job* job; size_t blk; uint64_t zeros; } ue_st;
typedef struct { ue_job* jobs; size_t n, next; } ue_ctx;

static inline unsigned ue_u16(const uint8_t* p)
{
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static int ue_more(const uint8_t** ip, const uint8_t* limit, int initial, size_t* len)
{
    if (initial && *ip >= limit) return -1;
    size_t l = 0;
    for (;;) {
        unsigned s = **ip;
        (*ip)++;
        l += s;
        if (*ip > limit) return -1;
        if (s != 255) { *len = l; return 0; }
    }
}

#define UE_CAT2(a, b) a##b
#define UE_CAT(a, b) UE_CAT2(a, b)
#define UE_SFX _base
#define UE_ATTR
#define UE_W512 0
#include "ue_kway.h"
#undef UE_SFX
#undef UE_ATTR
#undef UE_W512
#ifdef UE_DV_X86
#define UE_SFX _512
#define UE_ATTR __attribute__((target("avx512f,avx512bw,avx2,bmi,bmi2")))
#define UE_W512 1
#include "ue_kway.h"
#undef UE_SFX
#undef UE_ATTR
#undef UE_W512
#endif

void event_vision_sdk_lz4_frames(ue_job* jobs, size_t n)
{
    ue_ctx c = { jobs, n, 0 };
    for (size_t i = 0; i < n; i++) { jobs[i].len = -1; jobs[i].zeros = 0; }
#ifdef UE_DV_X86
    if (ue_dv_512()) { ue_run_512(&c); return; }
#endif
    ue_run_base(&c);
}
