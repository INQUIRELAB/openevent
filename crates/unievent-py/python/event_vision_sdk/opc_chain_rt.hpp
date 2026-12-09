#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <limits.h>
#include <pthread.h>
#include <vector>

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t  i32;
typedef int64_t  i64;

#define CH_IMAX INT64_MAX
#define CH_IMIN INT64_MIN

enum {
    CH_MAX_THREADS = 16,
    CH_SEG = 8192,
    CH_BAND_ROWS = 45,
    CH_MAX_BANDS = 128,
    CH_FIFO_PAGE_BYTES = 4096,
    CH_FIFO_PAGE_WORDS = (CH_FIFO_PAGE_BYTES - 8) / 4,
    CH_TOK_VECT = 1u << 31,
    CH_TOK_SAME_AGE = 1u << 30,
    CH_STREAM_CHUNK_WORDS = 1048576
};

struct RawBufC {
    u8 *buf;
    size_t buf_cap;
    size_t file_size;
    size_t hdr_off;
    const u16 *w;
    i64 n;
    int owned;
    int is_mmap;
    void *map_base;
    size_t map_len;
};

struct RawStreamC {
    int fd;
    size_t file_size;
    size_t hdr_off;
    size_t file_pos;
    u16 *buf;
    i64 cap;
    i64 len;
    i64 pos;
    int eof;
    int owned;
};

struct ChainEnt {
    i64 base, loops, low;
    int hv, g;
    u16 y_word, vb_word;
    u8  has_y, has_vb, has_th, pad;
};

struct ChainIndexC {
    const u16 *w;
    i64 n, nseg, f0;
    int seg, H, W;
    i64 t_first, t_last;
    int is_mono;
    int is_strict_mono;
    ChainEnt *ent;
    i64 *segt;
};

struct ChFifoPage {
    u32 next, used;
    u32 words[CH_FIFO_PAGE_WORDS];
};

struct ChThreadFifo {
    ChFifoPage *pages;
    u32 cap_pages;
    u32 *tail[CH_MAX_BANDS];
    u32 next_page;
};

struct ChRevTok {
    i64 t;
    u32 idx_flag;
    u32 mask;
};

struct ChWorkerState {
    u32 *denoise_ts;
    size_t denoise_cap;
    u32 denoise_epoch;
    u16 *denoise_u16;
    size_t denoise_u16_cap;
    u32 *d_dirty;
    size_t d_dirty_cap;
    u32 *surf_ts;
    size_t surf_cap;
    u32 surf_epoch;
    u16 *surf_u16;
    size_t surf_u16_cap;
    u32 *seen_bits;
    size_t seen_cap;
    ChRevTok *rev_tok;
    size_t rev_tok_cap;
    u64 *blk_dirty;
    u64 *prev_blk_dirty;
    size_t blk_cap;
    size_t prev_blk_words;
    int prev_blk_mode;
    u8 *dirty_mask;
    size_t dirty_mask_cap;
    u32 *dirty;
    size_t dirty_cap;
    size_t prev_ndirty;
    size_t prev_b0[16];
    size_t prev_b1[16];
    int prev_vox_used_ev;
    int prev_vox_single;
    u32 *ev_pix;
    u32 *ev_trel;
    size_t ev_cap;
    float *out_buf;
    size_t out_cap;
    size_t last_out_elems;
    int last_sink;
    float *band_buf;
    size_t band_cap;
};

struct ChUncRec {
    u32 pq;
    i64 t;
};

typedef void (*ChPoolFn)(int tid, int nt, void *arg);

extern "C" {
void ch_core_init(int max_threads);
void ch_pool_run(int nt, ChPoolFn fn, void *arg);
void *ch_slab_acquire(size_t bytes, void **handle_out);
void  ch_slab_release(void *handle);
void  ch_slab_set_fresh(int fresh);
void *ch_fresh_alloc(size_t bytes);
void  ch_fresh_free(void *ptr);

int   ch_raw_map(const char *path, int populate, RawBufC *out);
void  ch_madvise_populate(const void *ptr, size_t len);
int   ch_raw_read_all(const char *path, int nt, int reuse, RawBufC *out);
void  ch_raw_buf_release(RawBufC *m);
int   ch_stream_open(const char *path, int reuse, RawStreamC *out);
int   ch_stream_refill(RawStreamC *s);
void  ch_stream_close(RawStreamC *s);

i64   ch_find_first_high(const u16 *w, i64 n);
i64   ch_find_first_ts(const u16 *w, i64 n, i64 f0, int H, int W);
i64   ch_find_last_ts_fast(const u16 *w, i64 n, i64 f0, int H, int W);
i64   ch_tail_seek(const u16 *w, i64 n, i64 horizon_us);
i64   ch_tail_seek_aligned(const u16 *w, i64 n, i64 f0, i64 horizon_us, i64 *p_hor_out);
void  ch_light_index_build(ChainIndexC *idx, const u16 *w, i64 n, i64 start_off, int H, int W, int nt);
void  ch_light_index_free(ChainIndexC *idx);
void  ch_index_blocks(const ChainIndexC *idx, i64 T0, i64 T1, i64 *j0_out, i64 *j1_out);

ChWorkerState *ch_worker_state_get(int tid);
void ch_worker_ensure_denoise(ChWorkerState *st, size_t n);
void ch_worker_ensure_denoise_u16(ChWorkerState *st, size_t n);
void ch_worker_ensure_ddirty(ChWorkerState *st, size_t n);
void ch_worker_ensure_surf(ChWorkerState *st, size_t n);
void ch_worker_ensure_surf_u16(ChWorkerState *st, size_t n);
void ch_worker_ensure_seen(ChWorkerState *st, size_t nwords);
void ch_worker_ensure_rev_tok(ChWorkerState *st, size_t n);
void ch_worker_ensure_blk(ChWorkerState *st, size_t nwords);
void ch_worker_ensure_dmask(ChWorkerState *st, size_t n);
void ch_worker_ensure_dirty(ChWorkerState *st, size_t n);
void ch_worker_ensure_ev(ChWorkerState *st, size_t n);
void ch_worker_ensure_out(ChWorkerState *st, size_t n, int sink_id);
void ch_worker_ensure_band(ChWorkerState *st, size_t n);
ChThreadFifo *ch_fifo_get(int tid, int nbands, size_t est_events);
}

struct ChLuts {
    alignas(64) u16 sh[5][32];
    alignas(64) u16 iota[32];
    ChLuts() {
        for (int k = 0; k < 5; ++k)
            for (int i = 0; i < 32; ++i)
                sh[k][i] = (u16)(i >= (1 << k) ? i - (1 << k) : 0);
        for (int i = 0; i < 32; ++i) iota[i] = (u16)i;
    }
};
static const ChLuts CH_LUTS;

static inline __m512i ch_prop32(__m512i v, u32 has, u16 carry,
                                __m512i s0, __m512i s1, __m512i s2, __m512i s3, __m512i s4) {
    if (!(has & 1u)) {
        v = _mm512_mask_mov_epi16(v, (__mmask32)1u, _mm512_set1_epi16((short)carry));
        has |= 1u;
    }
    u32 f;
    f = ~has & (has << 1);  v = _mm512_mask_permutexvar_epi16(v, (__mmask32)f, s0, v); has |= has << 1;
    f = ~has & (has << 2);  v = _mm512_mask_permutexvar_epi16(v, (__mmask32)f, s1, v); has |= has << 2;
    f = ~has & (has << 4);  v = _mm512_mask_permutexvar_epi16(v, (__mmask32)f, s2, v); has |= has << 4;
    f = ~has & (has << 8);  v = _mm512_mask_permutexvar_epi16(v, (__mmask32)f, s3, v); has |= has << 8;
    f = ~has & (has << 16); v = _mm512_mask_permutexvar_epi16(v, (__mmask32)f, s4, v);
    return v;
}

static inline u32 ch_vec_mask_at(const u16 *w, i64 idx, i64 n) {
    if (__builtin_expect(idx + 4 <= n, 1)) {
        u64 pkt; memcpy(&pkt, w + idx, 8);
        return (u32)_pext_u64(pkt, 0x00FF0FFF0FFFULL);
    }
    return (w[idx] & 0xFFFu) | ((u32)(w[idx + 1] & 0xFFFu) << 12) | ((u32)(w[idx + 2] & 0xFFu) << 24);
}

static inline u32 ch_bitrev32(u32 x) {
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
    return __builtin_bswap32(x);
}

static inline u32 ch_refr_vec32_kept(u32 *row, u32 m, u32 key, u32 dt32) {
    const __m512i vk = _mm512_set1_epi32((int)key);
    const __m512i vdt = _mm512_set1_epi32((int)dt32);
    u32 mk = 0;
    if (m & 0xFFFFu) {
        __mmask16 m0 = (__mmask16)m;
        __m512i p0 = _mm512_loadu_si512(row);
        __mmask16 k0 = m0 & _mm512_cmpge_epu32_mask(_mm512_sub_epi32(vk, p0), vdt);
        if (k0) _mm512_mask_storeu_epi32(row, k0, vk);
        mk |= (u32)k0;
    }
    if (m >> 16) {
        __mmask16 m1 = (__mmask16)(m >> 16);
        __m512i p1 = _mm512_loadu_si512(row + 16);
        __mmask16 k1 = m1 & _mm512_cmpge_epu32_mask(_mm512_sub_epi32(vk, p1), vdt);
        if (k1) _mm512_mask_storeu_epi32(row + 16, k1, vk);
        mk |= ((u32)k1 << 16);
    }
    return mk;
}

static inline u32 ch_refr_vec32_all(u32 *row, u32 m, u32 key, u32 dt32) {
    const __m512i vk = _mm512_set1_epi32((int)key);
    const __m512i vdt = _mm512_set1_epi32((int)dt32);
    u32 mk = 0;
    if (m & 0xFFFFu) {
        __mmask16 m0 = (__mmask16)m;
        __m512i p0 = _mm512_loadu_si512(row);
        __mmask16 k0 = m0 & _mm512_cmpge_epu32_mask(_mm512_sub_epi32(vk, p0), vdt);
        _mm512_mask_storeu_epi32(row, m0, vk);
        mk |= (u32)k0;
    }
    if (m >> 16) {
        __mmask16 m1 = (__mmask16)(m >> 16);
        __m512i p1 = _mm512_loadu_si512(row + 16);
        __mmask16 k1 = m1 & _mm512_cmpge_epu32_mask(_mm512_sub_epi32(vk, p1), vdt);
        _mm512_mask_storeu_epi32(row + 16, m1, vk);
        mk |= ((u32)k1 << 16);
    }
    return mk;
}

static inline u32 ch_baf_vec32_block(u32 *md, int stride, u32 m, u32 key, u32 fl) {
    const __m512i vk = _mm512_set1_epi32((int)key);
    const __m512i vfl = _mm512_set1_epi32((int)fl);
    u32 *up = md - stride;
    u32 *dn = md + stride;
    u32 mk = 0;
    if (m & 0xFFFFu) {
        __mmask16 m0 = (__mmask16)m;
        __m512i mx = _mm512_max_epu32(_mm512_loadu_si512(up - 1), _mm512_loadu_si512(up));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(up + 1));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(md - 1));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(md + 1));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(dn - 1));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(dn));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(dn + 1));
        __mmask16 k0 = m0 & (_mm512_cmpge_epu32_mask(mx, vfl) | (__mmask16)(m << 1));
        mk |= (u32)k0;
    }
    if (m >> 16) {
        __mmask16 m1 = (__mmask16)(m >> 16);
        __m512i mx = _mm512_max_epu32(_mm512_loadu_si512(up + 15), _mm512_loadu_si512(up + 16));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(up + 17));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(md + 15));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(md + 17));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(dn + 15));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(dn + 16));
        mx = _mm512_max_epu32(mx, _mm512_loadu_si512(dn + 17));
        __mmask16 k1 = m1 & (_mm512_cmpge_epu32_mask(mx, vfl) | (__mmask16)(m >> 15));
        mk |= ((u32)k1 << 16);
    }
    if (m & 0xFFFFu) _mm512_mask_storeu_epi32(md, (__mmask16)m, vk);
    if (m >> 16) _mm512_mask_storeu_epi32(md + 16, (__mmask16)(m >> 16), vk);
    return mk;
}

static inline u32 ch_max8_u32(const u32 *up, const u32 *md, const u32 *dn) {
    __m128i u = _mm_loadu_si128((const __m128i *)(up - 1));
    __m128i m = _mm_and_si128(_mm_loadu_si128((const __m128i *)(md - 1)), _mm_setr_epi32(-1, 0, -1, 0));
    __m128i d = _mm_loadu_si128((const __m128i *)(dn - 1));
    __m128i mx = _mm_max_epu32(_mm_max_epu32(u, d), m);
    u32 a = (u32)_mm_cvtsi128_si32(mx);
    u32 b = (u32)_mm_extract_epi32(mx, 1);
    u32 c = (u32)_mm_extract_epi32(mx, 2);
    if (b > a) a = b;
    if (c > a) a = c;
    return a;
}

static inline u16 ch_max8_u16(const u16 *up, const u16 *md, const u16 *dn) {
    __m128i u = _mm_loadl_epi64((const __m128i *)(up - 1));
    __m128i d = _mm_loadl_epi64((const __m128i *)(dn - 1));
    __m128i m = _mm_and_si128(_mm_loadl_epi64((const __m128i *)(md - 1)), _mm_set_epi64x(0, 0x0000FFFF0000FFFFLL));
    __m128i mx = _mm_max_epu16(_mm_max_epu16(u, d), m);
    mx = _mm_max_epu16(mx, _mm_shufflelo_epi16(mx, 0x09));
    mx = _mm_max_epu16(mx, _mm_shufflelo_epi16(mx, 0x01));
    return (u16)_mm_cvtsi128_si32(mx);
}

static inline u32 ch_refr_vec32_kept_u16(u16 *row, u32 m, u16 key, u16 dt16) {
    const __m512i vk = _mm512_set1_epi16((short)key);
    const __m512i vdt = _mm512_set1_epi16((short)dt16);
    __m512i p = _mm512_loadu_si512(row);
    __mmask32 k = (__mmask32)m & _mm512_cmpge_epu16_mask(_mm512_subs_epu16(vk, p), vdt);
    if (k) _mm512_mask_storeu_epi16(row, k, vk);
    return (u32)k;
}

static inline u32 ch_refr_vec32_all_u16(u16 *row, u32 m, u16 key, u16 dt16) {
    const __m512i vk = _mm512_set1_epi16((short)key);
    const __m512i vdt = _mm512_set1_epi16((short)dt16);
    __m512i p = _mm512_loadu_si512(row);
    __mmask32 k = (__mmask32)m & _mm512_cmpge_epu16_mask(_mm512_subs_epu16(vk, p), vdt);
    _mm512_mask_storeu_epi16(row, (__mmask32)m, vk);
    return (u32)k;
}

static inline u32 ch_baf_vec32_block_u16(u16 *md, int stride, u32 m, u16 key, u16 fl) {
    const __m512i vk = _mm512_set1_epi16((short)key);
    const __m512i vfl = _mm512_set1_epi16((short)fl);
    u16 *up = md - stride, *dn = md + stride;
    __m512i mx = _mm512_max_epu16(_mm512_loadu_si512(up - 1), _mm512_loadu_si512(up));
    mx = _mm512_max_epu16(mx, _mm512_loadu_si512(up + 1));
    mx = _mm512_max_epu16(mx, _mm512_loadu_si512(md - 1));
    mx = _mm512_max_epu16(mx, _mm512_loadu_si512(md + 1));
    mx = _mm512_max_epu16(mx, _mm512_loadu_si512(dn - 1));
    mx = _mm512_max_epu16(mx, _mm512_loadu_si512(dn));
    mx = _mm512_max_epu16(mx, _mm512_loadu_si512(dn + 1));
    u32 mk = m & ((u32)_mm512_cmpge_epu16_mask(mx, vfl) | (m << 1));
    _mm512_mask_storeu_epi16(md, (__mmask32)m, vk);
    return mk;
}

static inline void ch_rebase_u16(u16 *buf, size_t n, u16 shift) {
    const __m512i vs = _mm512_set1_epi16((short)shift);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i v = _mm512_loadu_si512(buf + i);
        _mm512_storeu_si512(buf + i, _mm512_subs_epu16(v, vs));
    }
    for (; i < n; ++i) buf[i] = (buf[i] > shift) ? (u16)(buf[i] - shift) : (u16)0;
}

static inline void ch_vox_add_vec32(float *p0, float *p1, u32 m, float f0, float f1) {
    if (__builtin_expect(__builtin_popcount(m) <= 4, 1)) {
        u32 mm = m;
        if (p0 && p1) {
            while (mm) {
                unsigned bit = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                p0[bit] += f0;
                p1[bit] += f1;
            }
        } else if (p0) {
            while (mm) {
                unsigned bit = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                p0[bit] += f0;
            }
        } else if (p1) {
            while (mm) {
                unsigned bit = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                p1[bit] += f1;
            }
        }
        return;
    }
    if (p0) {
        __m512 vf0 = _mm512_set1_ps(f0);
        if (m & 0xFFFFu) {
            __mmask16 m0 = (__mmask16)m;
            __m512 cur = _mm512_loadu_ps(p0);
            _mm512_storeu_ps(p0, _mm512_mask_add_ps(cur, m0, cur, vf0));
        }
        if (m >> 16) {
            __mmask16 m1 = (__mmask16)(m >> 16);
            __m512 cur = _mm512_loadu_ps(p0 + 16);
            _mm512_storeu_ps(p0 + 16, _mm512_mask_add_ps(cur, m1, cur, vf0));
        }
    }
    if (p1) {
        __m512 vf1 = _mm512_set1_ps(f1);
        if (m & 0xFFFFu) {
            __mmask16 m0 = (__mmask16)m;
            __m512 cur = _mm512_loadu_ps(p1);
            _mm512_storeu_ps(p1, _mm512_mask_add_ps(cur, m0, cur, vf1));
        }
        if (m >> 16) {
            __mmask16 m1 = (__mmask16)(m >> 16);
            __m512 cur = _mm512_loadu_ps(p1 + 16);
            _mm512_storeu_ps(p1 + 16, _mm512_mask_add_ps(cur, m1, cur, vf1));
        }
    }
}

static inline void ch_fifo_reset(ChThreadFifo *f, int nbands) {
    f->next_page = (u32)nbands;
    for (int b = 0; b < nbands; ++b) {
        f->pages[b].next = 0;
        f->pages[b].used = 0;
        f->tail[b] = f->pages[b].words;
    }
}

static inline u32 *ch_fifo_space(ChThreadFifo *f, unsigned band, unsigned nwords) {
    u32 *tail = f->tail[band];
    uintptr_t prev = (uintptr_t)tail - sizeof(u32);
    unsigned off = (unsigned)prev & (CH_FIFO_PAGE_BYTES - 1);
    if (__builtin_expect(off + nwords * sizeof(u32) >= CH_FIFO_PAGE_BYTES, 0)) {
        ChFifoPage *pg = (ChFifoPage *)(prev - off);
        pg->used = (off + sizeof(u32) - 8) / sizeof(u32);
        u32 np = f->next_page++;
        if (__builtin_expect(np >= f->cap_pages, 0)) {
            fprintf(stderr, "FATAL: CH FIFO exhausted (%u >= %u)\n", np, f->cap_pages);
            exit(2);
        }
        pg->next = np;
        tail = f->pages[np].words;
    }
    return tail;
}
