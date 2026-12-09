#define _POSIX_C_SOURCE 200809L
#include "oes6.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VBMI2__)
#define OES6_AVX512 1
#endif

enum {
    BLK = OES6_BLOCK,
    LANES = 16,
    SCALE = 12,
    SLOTS = 1 << SCALE,
    ESC = 4095,
    KEEP = 3071,
    CSCALE = 10,
    CSLOTS = 1 << CSCALE,
    BSCALE = 12,
    BSLOTS = 1 << BSCALE,
    FHEAD = 40,
    DIRE = 16
};

enum { PL_RAW = 0, PL_CONST = 1, PL_ANS = 2, PL_BITMAP = 3, PL_SPLIT = 4, PL_BIT8 = 5 };
enum { PK_LITERAL = 0, PK_MODEL = 1, PK_MODEL_EX = 2 };
enum { TOK_NONE = 0, TOK_DUP = 1, TOK_VEC12 = 2 };
enum { DT_PLAIN = 0, DT_SUB = 1, DT_ZRUN = 2, DT_CTX_SIMD = 3, DT_MB = 4, DT_EWMA = 5 };
enum {
    SP_XY = 0,
    SP_DXY = 1,
    SP_TILE_SUB = 2,
    SP_ROW_LASTX = 3,
    SP_ROWBAND8 = 4,
    SP_RO_TILE = 5,
    SP_ROWBAND16 = 6,
    SP_CTX_T8_WF = 7,
    SP_CTX_S64_WF = 8,
    SP_CTX_ROW_WF = 9,
    SP_ROWBAND_FAST = 10,
    SP_ROW_MTF32 = 11,
    SP_ROW_WF64 = 12
};
enum { POL_PLAIN = 0, POL_ROW_PDEP = 1, POL_CELL_2CTX = 2, POL_BIN64 = 3, POL_CELL_XYT = 4, POL_Q8_P128 = 5 };

typedef oes6_event Event;
_Static_assert(sizeof(Event) == 16, "ev16");

static inline uint16_t rd16(const void *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const void *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd64(const void *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline void wr16(void *p, uint16_t v) { memcpy(p, &v, 2); }
static inline void wr32(void *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void wr64(void *p, uint64_t v) { memcpy(p, &v, 8); }

static inline unsigned ilog2_u64(uint64_t v) { return v ? (unsigned)(63 - __builtin_clzll(v)) : 0; }

static size_t put_vu(uint8_t *out, uint32_t v) {
    size_t k = 0;
    while (v >= 128u) { out[k++] = (uint8_t)(v | 128u); v >>= 7; }
    out[k++] = (uint8_t)v;
    return k;
}

static int get_vu(const uint8_t **p, const uint8_t *end, uint32_t *v) {
    uint32_t r = 0, s = 0;
    while (*p < end && s < 35u) {
        uint8_t b = *(*p)++;
        r |= (uint32_t)(b & 127u) << s;
        if (!(b & 128u)) { *v = r; return 1; }
        s += 7u;
    }
    return 0;
}

static size_t put_vu64(uint8_t *out, uint64_t v) {
    size_t k = 0;
    while (v >= 128ULL) { out[k++] = (uint8_t)(v | 128ULL); v >>= 7; }
    out[k++] = (uint8_t)v;
    return k;
}

static int get_vu64(const uint8_t **p, const uint8_t *end, uint64_t *v) {
    uint64_t r = 0; unsigned s = 0;
    while (*p < end && s < 70u) {
        uint8_t b = *(*p)++;
        r |= (uint64_t)(b & 127u) << s;
        if (!(b & 128u)) { *v = r; return 1; }
        s += 7u;
    }
    return 0;
}

static size_t put_blob(uint8_t *out, const uint8_t *src, size_t len) {
    size_t k = put_vu(out, (uint32_t)len);
    memcpy(out + k, src, len);
    return k + len;
}

static int get_blob(const uint8_t **p, const uint8_t *end, const uint8_t **ptr, size_t *len) {
    uint32_t l;
    if (!get_vu(p, end, &l) || l > (size_t)(end - *p)) return 0;
    *ptr = *p; *len = l; *p += l;
    return 1;
}

typedef struct {
    uint8_t *buf;
    size_t pos;
    uint64_t acc;
    unsigned bits;
} BitW;

static inline void bw_init(BitW *w, uint8_t *buf) { w->buf = buf; w->pos = 0; w->acc = 0; w->bits = 0; }

static inline void bw_put(BitW *w, uint64_t v, unsigned nb) {
    if (!nb) return;
    if (nb <= 56) {
        w->acc |= (v & ((1ULL << nb) - 1ULL)) << w->bits;
        w->bits += nb;
        while (w->bits >= 8) {
            w->buf[w->pos++] = (uint8_t)w->acc;
            w->acc >>= 8;
            w->bits -= 8;
        }
    } else {
        bw_put(w, v, 32);
        bw_put(w, v >> 32, nb - 32);
    }
}

static inline size_t bw_finish(BitW *w) {
    if (w->bits) { w->buf[w->pos++] = (uint8_t)w->acc; w->acc = 0; w->bits = 0; }
    return w->pos;
}

typedef struct {
    const uint8_t *buf, *end;
    uint64_t acc;
    unsigned bits;
} BitR;

static inline void br_init(BitR *r, const uint8_t *buf, size_t len) {
    r->buf = buf; r->end = buf + len; r->acc = 0; r->bits = 0;
}

static inline void br_fill(BitR *r) {
    while (r->bits <= 56 && r->buf < r->end) {
        r->acc |= (uint64_t)(*r->buf++) << r->bits;
        r->bits += 8;
    }
}

static inline uint64_t br_get(BitR *r, unsigned nb) {
    if (!nb) return 0;
    if (nb <= 56) {
        if (r->bits < nb) br_fill(r);
        uint64_t v = r->acc & ((1ULL << nb) - 1ULL);
        r->acc >>= nb;
        r->bits = r->bits >= nb ? r->bits - nb : 0;
        return v;
    }
    uint64_t lo = br_get(r, 32);
    uint64_t hi = br_get(r, nb - 32);
    return lo | (hi << 32);
}

static inline unsigned dt_enc(uint64_t dt, uint64_t *ex_val, unsigned *ex_bits) {
    if (dt < 128) { *ex_val = 0; *ex_bits = 0; return (unsigned)dt; }
    unsigned k = ilog2_u64(dt);
    unsigned m = (unsigned)((dt >> (k - 2)) & 3u);
    *ex_bits = k - 2;
    *ex_val = dt & ((1ULL << (k - 2)) - 1ULL);
    return 128u + (k - 7u) * 4u + m;
}

static inline uint64_t dt_dec(unsigned sym, BitR *br) {
    if (sym < 128u) return (uint64_t)sym;
    unsigned t = sym - 128u;
    unsigned k = 7u + (t >> 2);
    unsigned m = t & 3u;
    unsigned eb = k - 2u;
    return ((4ULL | (uint64_t)m) << eb) | br_get(br, eb);
}

static inline unsigned dt_fine_enc(uint64_t dt, uint64_t *ex_val, unsigned *ex_bits) {
    if (dt < 128ULL) { *ex_val = 0; *ex_bits = 0; return (unsigned)dt; }
    unsigned b = ilog2_u64(dt);
    unsigned q = (unsigned)((dt >> (b - 2u)) & 3ULL);
    unsigned eb = b - 2u;
    *ex_bits = eb;
    *ex_val = dt & ((1ULL << eb) - 1ULL);
    return 128u + ((b - 7u) << 2) + q;
}

static inline void bw_put64(BitW *w, uint64_t v, unsigned nb) {
    if (nb <= 48u) { bw_put(w, v, nb); return; }
    bw_put(w, v & 0xffffffffULL, 32u);
    bw_put(w, v >> 32, nb - 32u);
}

static inline uint64_t br_get64(BitR *r, unsigned nb) {
    if (nb <= 48u) return br_get(r, nb);
    uint64_t lo = br_get(r, 32u);
    uint64_t hi = br_get(r, nb - 32u);
    return lo | (hi << 32);
}

static inline uint64_t dt_fine_dec(unsigned sym, BitR *br) {
    if (__builtin_expect(sym < 128u, 1)) return (uint64_t)sym;
    unsigned u = sym - 128u;
    unsigned b = (u >> 2) + 7u;
    unsigned q = u & 3u;
    unsigned eb = b - 2u;
    return ((4ULL | (uint64_t)q) << eb) | br_get64(br, eb);
}

static inline unsigned select64_u(uint64_t m, unsigned r) {
#if defined(__BMI2__) && defined(__x86_64__)
    return (unsigned)__builtin_ctzll(_pdep_u64(1ULL << r, m));
#else
    while (r--) m &= m - 1ULL;
    return (unsigned)__builtin_ctzll(m);
#endif
}

static inline uint64_t wf_dilate3(const uint64_t *g0, const uint64_t *g1, unsigned y, unsigned s, unsigned NW, unsigned H) {
    uint64_t c = g0[(size_t)y * NW + s] | g1[(size_t)y * NW + s];
    if (y > 0) c |= g0[(size_t)(y - 1u) * NW + s] | g1[(size_t)(y - 1u) * NW + s];
    if (y + 1u < H) c |= g0[(size_t)(y + 1u) * NW + s] | g1[(size_t)(y + 1u) * NW + s];
    uint64_t w = c | (c << 1) | (c >> 1);
    if (s > 0) {
        uint64_t l = g0[(size_t)y * NW + (s - 1u)] | g1[(size_t)y * NW + (s - 1u)];
        if (y > 0) l |= g0[(size_t)(y - 1u) * NW + (s - 1u)] | g1[(size_t)(y - 1u) * NW + (s - 1u)];
        if (y + 1u < H) l |= g0[(size_t)(y + 1u) * NW + (s - 1u)] | g1[(size_t)(y + 1u) * NW + (s - 1u)];
        w |= (l >> 63);
    }
    if (s + 1u < NW) {
        uint64_t r = g0[(size_t)y * NW + (s + 1u)] | g1[(size_t)y * NW + (s + 1u)];
        if (y > 0) r |= g0[(size_t)(y - 1u) * NW + (s + 1u)] | g1[(size_t)(y - 1u) * NW + (s + 1u)];
        if (y + 1u < H) r |= g0[(size_t)(y + 1u) * NW + (s + 1u)] | g1[(size_t)(y + 1u) * NW + (s + 1u)];
        w |= (r << 63);
    }
    return w;
}

static inline unsigned rank64_5t(unsigned v, uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3, uint64_t b4, uint64_t allow, unsigned *out_ctx) {
    b0 &= allow;
    b1 = (b1 & ~b0) & allow;
    uint64_t u1 = b0 | b1;
    b2 = (b2 & ~u1) & allow;
    uint64_t u2 = u1 | b2;
    b3 = (b3 & ~u2) & allow;
    uint64_t u3 = u2 | b3;
    b4 = (b4 & ~u3) & allow;
    uint64_t bit = 1ULL << v;
    unsigned p0 = (unsigned)__builtin_popcountll(b0);
    unsigned p1 = (unsigned)__builtin_popcountll(b1);
    unsigned p2 = (unsigned)__builtin_popcountll(b2);
    unsigned p3 = (unsigned)__builtin_popcountll(b3);
    unsigned p4 = (unsigned)__builtin_popcountll(b4);
    unsigned pop = p0 + p1 + p2;
    *out_ctx = (pop == 0u) ? 0u : (pop <= 4u ? 1u : (pop <= 16u ? 2u : 3u));
    if (b0 & bit) return (unsigned)__builtin_popcountll(b0 & (bit - 1ULL));
    if (b1 & bit) return p0 + (unsigned)__builtin_popcountll(b1 & (bit - 1ULL));
    if (b2 & bit) return p0 + p1 + (unsigned)__builtin_popcountll(b2 & (bit - 1ULL));
    if (b3 & bit) return p0 + p1 + p2 + (unsigned)__builtin_popcountll(b3 & (bit - 1ULL));
    if (b4 & bit) return p0 + p1 + p2 + p3 + (unsigned)__builtin_popcountll(b4 & (bit - 1ULL));
    uint64_t rest = allow & ~(b0 | b1 | b2 | b3 | b4);
    return p0 + p1 + p2 + p3 + p4 + (unsigned)__builtin_popcountll(rest & (bit - 1ULL));
}

static inline unsigned ctx64_5t(uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3, uint64_t b4, uint64_t allow,
                                uint64_t *o0, uint64_t *o1, uint64_t *o2, uint64_t *o3, uint64_t *o4,
                                unsigned *op0, unsigned *op1, unsigned *op2, unsigned *op3, unsigned *op4) {
    b0 &= allow;
    b1 = (b1 & ~b0) & allow;
    uint64_t u1 = b0 | b1;
    b2 = (b2 & ~u1) & allow;
    uint64_t u2 = u1 | b2;
    b3 = (b3 & ~u2) & allow;
    uint64_t u3 = u2 | b3;
    b4 = (b4 & ~u3) & allow;
    unsigned p0 = (unsigned)__builtin_popcountll(b0);
    unsigned p1 = (unsigned)__builtin_popcountll(b1);
    unsigned p2 = (unsigned)__builtin_popcountll(b2);
    unsigned p3 = (unsigned)__builtin_popcountll(b3);
    unsigned p4 = (unsigned)__builtin_popcountll(b4);
    *o0 = b0; *o1 = b1; *o2 = b2; *o3 = b3; *o4 = b4;
    *op0 = p0; *op1 = p1; *op2 = p2; *op3 = p3; *op4 = p4;
    unsigned pop = p0 + p1 + p2;
    return (pop == 0u) ? 0u : (pop <= 4u ? 1u : (pop <= 16u ? 2u : 3u));
}

static inline int unrank64_5t(unsigned rk, uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3, uint64_t b4, uint64_t allow,
                              unsigned p0, unsigned p1, unsigned p2, unsigned p3, unsigned p4, unsigned *out_v) {
    if (rk < p0) { *out_v = select64_u(b0, rk); return 1; }
    rk -= p0;
    if (rk < p1) { *out_v = select64_u(b1, rk); return 1; }
    rk -= p1;
    if (rk < p2) { *out_v = select64_u(b2, rk); return 1; }
    rk -= p2;
    if (rk < p3) { *out_v = select64_u(b3, rk); return 1; }
    rk -= p3;
    if (rk < p4) { *out_v = select64_u(b4, rk); return 1; }
    rk -= p4;
    uint64_t rest = allow & ~(b0 | b1 | b2 | b3 | b4);
    unsigned pr = (unsigned)__builtin_popcountll(rest);
    if (rk >= pr) return 0;
    *out_v = select64_u(rest, rk);
    return 1;
}

static inline unsigned rank_rows_s(unsigned y, unsigned H, const uint64_t *rh0, const uint64_t *rh1,
                                   const uint64_t *rw0, const uint64_t *rw1, const uint64_t *rl0, const uint64_t *rl1, unsigned *out_ctx) {
    unsigned NW = (H + 63u) >> 6;
    uint64_t b0[16], b1[16], b2[16], b3[16];
    unsigned p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    for (unsigned w = 0; w < NW; ++w) {
        uint64_t valid = (w + 1u == NW && (H & 63u)) ? ((1ULL << (H & 63u)) - 1ULL) : ~0ULL;
        uint64_t h = rh0[w] | rh1[w];
        uint64_t dh = h | (h << 1) | (h >> 1);
        if (w > 0) dh |= ((rh0[w - 1u] | rh1[w - 1u]) >> 63);
        if (w + 1u < NW) dh |= ((rh0[w + 1u] | rh1[w + 1u]) << 63);
        uint64_t wm = rw0[w] | rw1[w];
        uint64_t dw = wm | (wm << 1) | (wm >> 1);
        if (w > 0) dw |= ((rw0[w - 1u] | rw1[w - 1u]) >> 63);
        if (w + 1u < NW) dw |= ((rw0[w + 1u] | rw1[w + 1u]) << 63);
        uint64_t lg = rl0[w] | rl1[w];
        b0[w] = h & valid;
        b1[w] = (dh & ~b0[w]) & valid;
        uint64_t u1 = b0[w] | b1[w];
        b2[w] = ((wm | dw) & ~u1) & valid;
        uint64_t u2 = u1 | b2[w];
        b3[w] = (lg & ~u2) & valid;
        p0 += (unsigned)__builtin_popcountll(b0[w]);
        p1 += (unsigned)__builtin_popcountll(b1[w]);
        p2 += (unsigned)__builtin_popcountll(b2[w]);
        p3 += (unsigned)__builtin_popcountll(b3[w]);
    }
    unsigned pop = p0 + p1;
    *out_ctx = (pop <= 16u) ? 0u : (pop <= 64u ? 1u : 2u);
    unsigned wy = y >> 6, by = y & 63u;
    uint64_t bit = 1ULL << by, mask = bit - 1ULL;
    if (b0[wy] & bit) { unsigned r = 0; for (unsigned w = 0; w < wy; ++w) r += (unsigned)__builtin_popcountll(b0[w]); return r + (unsigned)__builtin_popcountll(b0[wy] & mask); }
    if (b1[wy] & bit) { unsigned r = p0; for (unsigned w = 0; w < wy; ++w) r += (unsigned)__builtin_popcountll(b1[w]); return r + (unsigned)__builtin_popcountll(b1[wy] & mask); }
    if (b2[wy] & bit) { unsigned r = p0 + p1; for (unsigned w = 0; w < wy; ++w) r += (unsigned)__builtin_popcountll(b2[w]); return r + (unsigned)__builtin_popcountll(b2[wy] & mask); }
    if (b3[wy] & bit) { unsigned r = p0 + p1 + p2; for (unsigned w = 0; w < wy; ++w) r += (unsigned)__builtin_popcountll(b3[w]); return r + (unsigned)__builtin_popcountll(b3[wy] & mask); }
    unsigned r = p0 + p1 + p2 + p3;
    for (unsigned w = 0; w < wy; ++w) {
        uint64_t valid = (w + 1u == NW && (H & 63u)) ? ((1ULL << (H & 63u)) - 1ULL) : ~0ULL;
        r += (unsigned)__builtin_popcountll(valid & ~(b0[w] | b1[w] | b2[w] | b3[w]));
    }
    uint64_t valid = (wy + 1u == NW && (H & 63u)) ? ((1ULL << (H & 63u)) - 1ULL) : ~0ULL;
    return r + (unsigned)__builtin_popcountll((valid & ~(b0[wy] | b1[wy] | b2[wy] | b3[wy])) & mask);
}

static inline unsigned rows_build_s(unsigned H, const uint64_t *rh0, const uint64_t *rh1,
                                    const uint64_t *rw0, const uint64_t *rw1, const uint64_t *rl0, const uint64_t *rl1,
                                    uint64_t *b0, uint64_t *b1, uint64_t *b2, uint64_t *b3,
                                    unsigned *op0, unsigned *op1, unsigned *op2, unsigned *op3) {
    unsigned NW = (H + 63u) >> 6;
    unsigned p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    for (unsigned w = 0; w < NW; ++w) {
        uint64_t valid = (w + 1u == NW && (H & 63u)) ? ((1ULL << (H & 63u)) - 1ULL) : ~0ULL;
        uint64_t h = rh0[w] | rh1[w];
        uint64_t dh = h | (h << 1) | (h >> 1);
        if (w > 0) dh |= ((rh0[w - 1u] | rh1[w - 1u]) >> 63);
        if (w + 1u < NW) dh |= ((rh0[w + 1u] | rh1[w + 1u]) << 63);
        uint64_t wm = rw0[w] | rw1[w];
        uint64_t dw = wm | (wm << 1) | (wm >> 1);
        if (w > 0) dw |= ((rw0[w - 1u] | rw1[w - 1u]) >> 63);
        if (w + 1u < NW) dw |= ((rw0[w + 1u] | rw1[w + 1u]) << 63);
        uint64_t lg = rl0[w] | rl1[w];
        b0[w] = h & valid;
        b1[w] = (dh & ~b0[w]) & valid;
        uint64_t u1 = b0[w] | b1[w];
        b2[w] = ((wm | dw) & ~u1) & valid;
        uint64_t u2 = u1 | b2[w];
        b3[w] = (lg & ~u2) & valid;
        p0 += (unsigned)__builtin_popcountll(b0[w]);
        p1 += (unsigned)__builtin_popcountll(b1[w]);
        p2 += (unsigned)__builtin_popcountll(b2[w]);
        p3 += (unsigned)__builtin_popcountll(b3[w]);
    }
    *op0 = p0; *op1 = p1; *op2 = p2; *op3 = p3;
    unsigned pop = p0 + p1;
    return (pop <= 16u) ? 0u : (pop <= 64u ? 1u : 2u);
}

static inline unsigned rows_ctx_only(unsigned H, const uint64_t *rh0, const uint64_t *rh1) {
    unsigned NW = (H + 63u) >> 6;
    unsigned pop = 0;
    for (unsigned w = 0; w < NW; ++w) {
        uint64_t valid = (w + 1u == NW && (H & 63u)) ? ((1ULL << (H & 63u)) - 1ULL) : ~0ULL;
        uint64_t h = rh0[w] | rh1[w];
        uint64_t dh = h | (h << 1) | (h >> 1);
        if (w > 0) dh |= ((rh0[w - 1u] | rh1[w - 1u]) >> 63);
        if (w + 1u < NW) dh |= ((rh0[w + 1u] | rh1[w + 1u]) << 63);
        pop += (unsigned)__builtin_popcountll(dh & valid);
    }
    return (pop <= 16u) ? 0u : (pop <= 64u ? 1u : 2u);
}

static inline int unrank_rows_s(unsigned rk, unsigned H,
                                const uint64_t *b0, const uint64_t *b1, const uint64_t *b2, const uint64_t *b3,
                                unsigned p0, unsigned p1, unsigned p2, unsigned p3, unsigned *out_y) {
    unsigned NW = (H + 63u) >> 6;
    if (rk < p0) {
        for (unsigned w = 0; w < NW; ++w) {
            unsigned c = (unsigned)__builtin_popcountll(b0[w]);
            if (rk < c) { *out_y = (w << 6) | select64_u(b0[w], rk); return 1; }
            rk -= c;
        }
        return 0;
    }
    rk -= p0;
    if (rk < p1) {
        for (unsigned w = 0; w < NW; ++w) {
            unsigned c = (unsigned)__builtin_popcountll(b1[w]);
            if (rk < c) { *out_y = (w << 6) | select64_u(b1[w], rk); return 1; }
            rk -= c;
        }
        return 0;
    }
    rk -= p1;
    if (rk < p2) {
        for (unsigned w = 0; w < NW; ++w) {
            unsigned c = (unsigned)__builtin_popcountll(b2[w]);
            if (rk < c) { *out_y = (w << 6) | select64_u(b2[w], rk); return 1; }
            rk -= c;
        }
        return 0;
    }
    rk -= p2;
    if (rk < p3) {
        for (unsigned w = 0; w < NW; ++w) {
            unsigned c = (unsigned)__builtin_popcountll(b3[w]);
            if (rk < c) { *out_y = (w << 6) | select64_u(b3[w], rk); return 1; }
            rk -= c;
        }
        return 0;
    }
    rk -= p3;
    for (unsigned w = 0; w < NW; ++w) {
        uint64_t valid = (w + 1u == NW && (H & 63u)) ? ((1ULL << (H & 63u)) - 1ULL) : ~0ULL;
        uint64_t rest = valid & ~(b0[w] | b1[w] | b2[w] | b3[w]);
        unsigned c = (unsigned)__builtin_popcountll(rest);
        if (rk < c) { *out_y = (w << 6) | select64_u(rest, rk); return 1; }
        rk -= c;
    }
    return 0;
}

static const int16_t SDELTA_LUT[33] = {
    0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8,
    9, -9, 10, -10, 11, -11, 12, -12, 13, -13, 14, -14, 15, -15, 16, -16
};

static inline uint16_t zz16(int d) { return (uint16_t)(((unsigned)d << 1) ^ (unsigned)(d >> 31)); }
static inline int16_t unzz16(uint16_t z) { return (int16_t)((z >> 1) ^ -(int16_t)(z & 1u)); }

static inline unsigned sdelta_enc(int d, uint64_t *ex_val, unsigned *ex_bits) {
    unsigned ad = d < 0 ? (unsigned)(-d) : (unsigned)d;
    if (ad == 0) { *ex_val = 0; *ex_bits = 0; return 0; }
    unsigned sg = d < 0 ? 1u : 0u;
    if (ad <= 16u) { *ex_val = 0; *ex_bits = 0; return 1u + (ad - 1u) * 2u + sg; }
    unsigned k = ilog2_u64(ad);
    unsigned m = (ad >> (k - 1)) & 1u;
    *ex_bits = k - 1;
    *ex_val = ad & ((1ULL << (k - 1)) - 1ULL);
    return 33u + ((k - 4u) * 2u + m) * 2u + sg;
}

static inline int sdelta_dec(unsigned sym, BitR *br) {
    if (sym <= 32u) return SDELTA_LUT[sym];
    unsigned t = sym - 33u;
    unsigned sg = t & 1u;
    t >>= 1;
    unsigned k = 4u + (t >> 1);
    unsigned m = t & 1u;
    unsigned eb = k - 1u;
    unsigned ad = ((2u | m) << eb) | (unsigned)br_get(br, eb);
    return sg ? -(int)ad : (int)ad;
}

static void sdelta_decode_array(const uint16_t *syms, unsigned n, const uint8_t *ex, size_t exl, int16_t *out) {
    if (exl == 0) {
        for (unsigned i = 0; i < n; ++i) {
            unsigned s = syms[i];
            out[i] = s <= 32u ? SDELTA_LUT[s] : 0;
        }
        return;
    }
    BitR br; br_init(&br, ex, exl);
    for (unsigned i = 0; i < n; ++i) {
        unsigned s = syms[i];
        out[i] = (int16_t)(s <= 32u ? SDELTA_LUT[s] : sdelta_dec(s, &br));
    }
}

typedef struct { uint16_t sym; uint32_t cnt; } Rank;

static int cmp_rank(const void *a, const void *b) {
    uint32_t x = ((const Rank *)a)->cnt, y = ((const Rank *)b)->cnt;
    return (y > x) - (y < x);
}

static size_t encode_symbols_raw(uint8_t *out, const uint16_t *in, unsigned n, int allow_bit8) {
    if (n == 0) { out[0] = PL_RAW; return 1; }
    unsigned highest = 0, eq = 1;
    for (unsigned i = 0; i < n; ++i) {
        unsigned s = in[i];
        if (s > highest) highest = s;
        eq &= (s == in[0]);
    }
    if (eq) { out[0] = PL_CONST; wr16(out + 1, in[0]); return 3; }

    unsigned rw = highest < 256u ? 1u : 2u;
    size_t best = 2u + (size_t)n * rw;
    if (highest == 1u) {
        size_t nb = (n + 7u) / 8u;
        out[0] = PL_BITMAP;
        memset(out + 1, 0, nb);
        for (unsigned i = 0; i < n; ++i) out[1 + (i >> 3)] |= (uint8_t)(in[i] << (i & 7u));
        best = 1u + nb;
    } else {
        out[0] = PL_RAW;
        out[1] = (uint8_t)rw;
        if (rw == 2u) memcpy(out + 2, in, 2u * (size_t)n);
        else for (unsigned i = 0; i < n; ++i) out[2 + i] = (uint8_t)in[i];
    }

    if (allow_bit8 && highest == 1u && n >= 128u) {
        unsigned nb = (n + 7u) / 8u;
        uint16_t *b8 = calloc(nb, sizeof(uint16_t));
        uint8_t *tmp = malloc(nb * 2u + 8192u);
        if (!b8 || !tmp) abort();
        for (unsigned i = 0; i < n; ++i) b8[i >> 3] |= (uint16_t)(in[i] << (i & 7u));
        size_t cl = encode_symbols_raw(tmp, b8, nb, 0);
        if (1u + cl < best) {
            out[0] = PL_BIT8;
            memcpy(out + 1, tmp, cl);
            best = 1u + cl;
        }
        free(b8); free(tmp);
        if (allow_bit8 >= 2 || best <= 1u + nb / 2u) return best;
    }
    if (allow_bit8 >= 2 && highest == 1u) return best;

    unsigned escape = highest >= ESC ? UINT16_MAX : ESC;
    uint32_t *count = calloc(escape + 1u, sizeof(uint32_t));
    uint16_t *freq = calloc(escape + 1u, sizeof(uint16_t));
    uint16_t *start = calloc(escape + 1u, sizeof(uint16_t));
    Rank *ranked = malloc((highest + 1u) * sizeof(Rank));
    if (!count || !freq || !start || !ranked) abort();
    for (unsigned i = 0; i < n; ++i) ++count[in[i]];
    unsigned used = 0;
    for (unsigned s = 0; s <= highest && s < escape; ++s)
        if (count[s]) ranked[used++] = (Rank){(uint16_t)s, count[s]};
    qsort(ranked, used, sizeof(ranked[0]), cmp_rank);

    unsigned keep = used, limit = used < KEEP ? used : KEEP;
    double best_cost = 1e300, head = 0.0, ln = log2((double)n);
    uint64_t esc0 = count[escape], tail_count = 0;
    for (unsigned i = limit; i < used; ++i) tail_count += ranked[i].cnt;
    uint64_t tail = esc0 + tail_count;
    for (unsigned i = 0; i < limit; ++i) head += (double)ranked[i].cnt * (ln - log2((double)ranked[i].cnt));
    for (unsigned k = limit; k > 0; --k) {
        double cost = head + (double)(k + (tail > 0)) * 20.0;
        if (tail) cost += (double)tail * (ln - log2((double)tail) + 16.0);
        if (cost < best_cost) { best_cost = cost; keep = k; }
        uint32_t c = ranked[k - 1].cnt;
        head -= (double)c * (ln - log2((double)c));
        tail += c;
    }
    if (keep == 0 || keep + (used > keep || count[escape] ? 1u : 0u) < 2u) goto done;

    uint32_t rem_esc = count[escape];
    for (unsigned i = keep; i < used; ++i) { rem_esc += ranked[i].cnt; count[ranked[i].sym] = 0; }
    count[escape] = rem_esc;
    unsigned n_active = 0;
    for (unsigned s = 0; s <= escape; ++s) if (count[s]) ++n_active;
    unsigned use12 = (n_active > 1024u) ? 1u : 0u;
    unsigned sc = use12 ? 12u : 11u;
    unsigned sl = 1u << sc;
    unsigned entries = 0, assigned = 0;
    double inv = (double)sl / (double)n;
    for (unsigned s = 0; s <= escape; ++s) {
        if (!count[s]) continue;
        unsigned f = (unsigned)llround((double)count[s] * inv);
        if (f < 1u) f = 1u;
        if (f >= sl) f = sl - 1u;
        freq[s] = (uint16_t)f;
        assigned += f;
        ++entries;
    }
    while (assigned > sl) {
        unsigned pick = 0; double worst = 1e300;
        for (unsigned s = 0; s <= escape; ++s) {
            if (freq[s] <= 1u) continue;
            double loss = (double)count[s] * log2((double)freq[s] / (double)(freq[s] - 1u));
            if (loss < worst) { worst = loss; pick = s; }
        }
        --freq[pick]; --assigned;
    }
    while (assigned < sl) {
        unsigned pick = 0; double gain = -1.0;
        for (unsigned s = 0; s <= escape; ++s) {
            if (!freq[s] || freq[s] >= sl - 1u) continue;
            double g = (double)count[s] * log2((double)(freq[s] + 1u) / (double)freq[s]);
            if (g > gain) { gain = g; pick = s; }
        }
        ++freq[pick]; ++assigned;
    }

    uint8_t *book = malloc(6u * (size_t)(KEEP + 4u));
    if (!book) abort();
    size_t book_sz = 0;
    unsigned sum = 0;
    int prev = -1;
    for (unsigned s = 0; s <= escape; ++s) {
        if (!freq[s]) continue;
        start[s] = (uint16_t)sum;
        sum += freq[s];
        book_sz += put_vu(book + book_sz, (uint32_t)((int)s - prev - 1));
        prev = (int)s;
    }
    unsigned seen = 0;
    for (unsigned s = 0; s <= escape; ++s) {
        if (!freq[s]) continue;
        if (++seen < entries) book_sz += put_vu(book + book_sz, freq[s] - 1u);
    }

    uint16_t *words = malloc(2u * (size_t)(n + 64u) * sizeof(uint16_t));
    uint16_t *escapes = malloc((size_t)(n + 64u) * sizeof(uint16_t));
    if (!words || !escapes) abort();
    uint16_t *wtail = words + 2u * (size_t)(n + 64u);
    uint16_t *lit = escapes + (size_t)(n + 64u);
    uint32_t state[LANES];
    for (unsigned l = 0; l < LANES; ++l) state[l] = 1u << 16;
    for (unsigned i = n; i-- > 0;) {
        unsigned l = i & (LANES - 1u);
        unsigned raw = in[i], s = freq[raw] ? raw : escape;
        if (s == escape) *--lit = (uint16_t)raw;
        unsigned f = freq[s];
        uint32_t v = state[l];
        uint32_t top = ((1u << (32u - sc)) * f);
        if (v >= top) { *--wtail = (uint16_t)v; v >>= 16; }
        state[l] = (v / f) * sl + (v % f) + start[s];
    }
    size_t nw = (size_t)((words + 2u * (size_t)(n + 64u)) - wtail);
    size_t ne = (size_t)((escapes + (size_t)(n + 64u)) - lit);
    size_t bytes = 1u + 12u + book_sz + sizeof(state) + 2u * (nw + ne) + 2u;
    if (bytes < best && nw < 0x1000000u && ne < 0x1000000u && book_sz < 65536u) {
        out[0] = PL_ANS;
        wr16(out + 1, (uint16_t)book_sz);
        wr16(out + 3, (uint16_t)(entries | (use12 << 14) | ((escape != ESC) << 15)));
        wr32(out + 5, (uint32_t)nw);
        wr32(out + 9, (uint32_t)ne);
        memcpy(out + 13, book, book_sz);
        uint8_t *body = out + 13 + book_sz;
        memcpy(body, state, sizeof(state));
        body += sizeof(state);
        memcpy(body, wtail, 2u * nw);
        memcpy(body + 2u * nw, lit, 2u * ne);
        wr16(body + 2u * (nw + ne), 0);
        best = bytes;
    }
    free(book); free(words); free(escapes);
done:
    free(count); free(freq); free(start); free(ranked);
    return best;
}

static size_t encode_plane_lv(uint8_t *out, const uint16_t *in, unsigned n, int allow_split, int level) {
    int ab = (level == 0) ? 2 : 1;
    size_t best = encode_symbols_raw(out, in, n, ab);
    if (!allow_split || n < 256u) return best;
    unsigned hi_max = 0;
    for (unsigned i = 0; i < n; ++i) if (in[i] > hi_max) hi_max = in[i];
    if (hi_max < 32u) return best;
    uint16_t *hi = malloc((size_t)n * 2u);
    uint8_t *cand = malloc(2u * (size_t)n + 16384u);
    if (!hi || !cand) abort();
    for (unsigned bits = 1u; bits <= 4u; bits <<= 1) {
        if ((hi_max >> bits) == 0) continue;
        for (unsigned i = 0; i < n; ++i) hi[i] = (uint16_t)(in[i] >> bits);
        size_t hl = encode_symbols_raw(cand + 2, hi, n, ab);
        unsigned per = 8u / bits, mask = (1u << bits) - 1u;
        size_t pk = (n + per - 1u) / per;
        if (2u + hl + pk < best) {
            cand[0] = PL_SPLIT;
            cand[1] = (uint8_t)bits;
            uint8_t *lo = cand + 2 + hl;
            memset(lo, 0, pk);
            for (unsigned i = 0; i < n; ++i) lo[i / per] |= (uint8_t)((in[i] & mask) << ((i % per) * bits));
            best = 2u + hl + pk;
            memcpy(out, cand, best);
        }
    }
    free(hi); free(cand);
    return best;
}

static size_t encode_plane(uint8_t *out, const uint16_t *in, unsigned n, int allow_split) {
    return encode_plane_lv(out, in, n, allow_split, 1);
}

typedef struct {
    uint64_t table[SLOTS];
    uint32_t table32[2048];
    uint32_t symbols[KEEP + 4];
    uint32_t st[LANES];
    unsigned wide, has_escape, split, scale, done, pack32;
    const uint8_t *head, *word, *wend, *lit, *lend, *low;
    uint16_t *out;
} PlaneDec;

static void split_finish(const PlaneDec *P, unsigned n) {
    unsigned bits = P->split, per = 8u / bits, mask = (1u << bits) - 1u, i = 0;
    const uint8_t *low = P->low;
    uint16_t *out = P->out;
#if OES6_AVX512 && defined(__BMI2__)
    __m128i sh = _mm_cvtsi32_si128((int)bits);
    uint64_t spread = UINT64_C(0x0101010101010101) * mask;
    for (; i + 16u <= n; i += 16u) {
        const uint8_t *src = low + i / per;
        uint64_t v = bits == 1u ? rd16(src) : bits == 2u ? rd32(src) : rd64(src);
        uint64_t a = _pdep_u64(v, spread);
        uint64_t b = _pdep_u64(v >> (8u * bits), spread);
        __m128i by = _mm_set_epi64x((long long)b, (long long)a);
        __m256i hi = _mm256_loadu_si256((const __m256i *)(out + i));
        __m256i lo = _mm256_cvtepu8_epi16(by);
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_or_si256(_mm256_sll_epi16(hi, sh), lo));
    }
#endif
    for (; i < n; ++i)
        out[i] = (uint16_t)((out[i] << bits) | ((low[i / per] >> ((i % per) * bits)) & mask));
}

static int ans_run_single_to(PlaneDec *P, uint16_t *out, unsigned n) {
    unsigned i = 0;
    uint32_t state[LANES];
    const uint8_t *word = P->word, *lit = P->lit;
    unsigned esc_sym = P->wide ? UINT16_MAX : ESC;
    unsigned sc = P->scale, sl = 1u << sc;
#if OES6_AVX512
    const __m512i low = _mm512_set1_epi32(1 << 16);
    const __m512i one = _mm512_set1_epi32(1);
    __m512i v = _mm512_loadu_si512(P->head);
    if (P->pack32) {
        const __m512i m11 = _mm512_set1_epi32(2047);
        const __m512i m10 = _mm512_set1_epi32(1023);
        for (; i + LANES <= n; i += LANES) {
            __m512i slot = _mm512_and_si512(v, m11);
            __m512i te = _mm512_i32gather_epi32(slot, (const void *)P->table32, 4);
            __m512i sym = _mm512_and_si512(te, m10);
            __m512i f = _mm512_add_epi32(one, _mm512_and_si512(_mm512_srli_epi32(te, 10), m11));
            __m512i item = _mm512_srli_epi32(te, 21);
            if (P->has_escape) {
                __mmask16 em = _mm512_cmpeq_epi32_mask(sym, m10);
                if (em) {
                    unsigned ec = (unsigned)__builtin_popcount((unsigned)em);
                    if ((size_t)(P->lend - lit) < 2u * ec) return 0;
                    __m256i raw = _mm256_maskz_expandloadu_epi16(em, lit);
                    lit += 2u * ec;
                    sym = _mm512_mask_mov_epi32(sym, em, _mm512_cvtepu16_epi32(raw));
                }
            }
            _mm256_storeu_si256((__m256i *)(out + i), _mm512_cvtepi32_epi16(sym));
            __m512i nv = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srli_epi32(v, 11)), item);
            __mmask16 m = _mm512_cmplt_epu32_mask(nv, low);
            unsigned c = (unsigned)__builtin_popcount((unsigned)m);
            if ((size_t)(P->wend - word) < 2u * c) return 0;
            __m256i fill = _mm256_maskz_expandloadu_epi16(m, word);
            word += 2u * c;
            v = _mm512_mask_or_epi32(nv, m, _mm512_slli_epi32(nv, 16), _mm512_cvtepu16_epi32(fill));
        }
    } else {
        const __m512i mask = _mm512_set1_epi32((int)(sl - 1u));
        const __m512i kmask = _mm512_set1_epi32(0xffff);
        const __m128i shv = _mm_cvtsi32_si128((int)sc);
        const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        for (; i + LANES <= n; i += LANES) {
            __m512i slot = _mm512_and_si512(v, mask);
            __m512i ga = _mm512_i32gather_epi64(_mm512_castsi512_si256(slot), (const void *)P->table, 8);
            __m512i gb = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(slot, 1), (const void *)P->table, 8);
            __m512i lo = _mm512_permutex2var_epi32(ga, even, gb);
            __m512i item = _mm512_permutex2var_epi32(ga, odd, gb);
            __m512i f = _mm512_add_epi32(one, _mm512_srli_epi32(lo, 16));
            __m512i sym = _mm512_and_si512(lo, kmask);
            if (P->has_escape) {
                __mmask16 em = _mm512_cmpeq_epi32_mask(sym, _mm512_set1_epi32((int)esc_sym));
                if (em) {
                    unsigned ec = (unsigned)__builtin_popcount((unsigned)em);
                    if ((size_t)(P->lend - lit) < 2u * ec) return 0;
                    __m256i raw = _mm256_maskz_expandloadu_epi16(em, lit);
                    lit += 2u * ec;
                    sym = _mm512_mask_mov_epi32(sym, em, _mm512_cvtepu16_epi32(raw));
                }
            }
            _mm256_storeu_si256((__m256i *)(out + i), _mm512_cvtepi32_epi16(sym));
            __m512i nv = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srl_epi32(v, shv)), item);
            __mmask16 m = _mm512_cmplt_epu32_mask(nv, low);
            unsigned c = (unsigned)__builtin_popcount((unsigned)m);
            if ((size_t)(P->wend - word) < 2u * c) return 0;
            __m256i fill = _mm256_maskz_expandloadu_epi16(m, word);
            word += 2u * c;
            v = _mm512_mask_or_epi32(nv, m, _mm512_slli_epi32(nv, 16), _mm512_cvtepu16_epi32(fill));
        }
    }
    _mm512_storeu_si512(state, v);
#else
    memcpy(state, P->head, sizeof(state));
#endif
    for (; i < n; ++i) {
        unsigned l = i & (LANES - 1u);
        uint32_t sv = state[l];
        unsigned sym, f, off;
        if (P->pack32) {
            uint32_t te = P->table32[sv & 2047u];
            sym = te & 1023u; f = ((te >> 10) & 2047u) + 1u; off = te >> 21;
            if (P->has_escape && sym == 1023u) {
                if ((size_t)(P->lend - lit) < 2u) return 0;
                sym = rd16(lit); lit += 2;
            }
        } else {
            uint64_t te = P->table[sv & (sl - 1u)];
            sym = (unsigned)(te & 0xffffu); f = (unsigned)((te >> 16) & 0xffffu) + 1u; off = (unsigned)(te >> 32);
            if (P->has_escape && sym == esc_sym) {
                if ((size_t)(P->lend - lit) < 2u) return 0;
                sym = rd16(lit); lit += 2;
            }
        }
        out[i] = (uint16_t)sym;
        sv = f * (sv >> sc) + off;
        if (sv < (1u << 16)) {
            if ((size_t)(P->wend - word) < 2u) return 0;
            sv = (sv << 16) | rd16(word); word += 2;
        }
        state[l] = sv;
    }
    return word == P->wend && lit == P->lend;
}

static int plane_prepare_inner(const uint8_t *in, size_t len, uint16_t *out, unsigned n, PlaneDec *P, uint16_t *tmp_b8) {
    if (len == 0) return 0;
    if (in[0] == PL_CONST) {
        if (len != 3u) return 0;
        uint16_t val = rd16(in + 1);
        for (unsigned i = 0; i < n; ++i) out[i] = val;
        return 1;
    }
    if (in[0] == PL_RAW) {
        if (!n) return len == 1u;
        if (len < 2u || (in[1] != 1u && in[1] != 2u) || len != 2u + (size_t)n * in[1]) return 0;
        if (in[1] == 2u) memcpy(out, in + 2, 2u * (size_t)n);
        else for (unsigned i = 0; i < n; ++i) out[i] = in[2 + i];
        return 1;
    }
    if (in[0] == PL_BITMAP) {
        size_t nb = (n + 7u) / 8u;
        if (len != 1u + nb) return 0;
        const uint8_t *bits = in + 1;
        unsigned i = 0;
#if OES6_AVX512
        const __m512i ones = _mm512_set1_epi16(1);
        for (; i + 32u <= n; i += 32u)
            _mm512_storeu_si512(out + i, _mm512_maskz_mov_epi16((__mmask32)rd32(bits + (i >> 3)), ones));
#endif
        for (; i < n; ++i) out[i] = (uint16_t)((bits[i >> 3] >> (i & 7u)) & 1u);
        return 1;
    }
    if (in[0] == PL_BIT8) {
        if (!tmp_b8 || len < 2u) return 0;
        unsigned nb = (n + 7u) / 8u;
        int r = plane_prepare_inner(in + 1, len - 1u, tmp_b8, nb, P, NULL);
        if (!r) return 0;
        if (r == 2 && !ans_run_single_to(P, tmp_b8, nb)) return 0;
        unsigned i = 0;
#if OES6_AVX512
        const __m512i ones = _mm512_set1_epi16(1);
        for (; i + 32u <= n; i += 32u) {
            uint32_t m = (uint32_t)tmp_b8[(i >> 3) + 0]
                       | ((uint32_t)tmp_b8[(i >> 3) + 1] << 8)
                       | ((uint32_t)tmp_b8[(i >> 3) + 2] << 16)
                       | ((uint32_t)tmp_b8[(i >> 3) + 3] << 24);
            _mm512_storeu_si512(out + i, _mm512_maskz_mov_epi16((__mmask32)m, ones));
        }
#endif
        for (; i < n; ++i) out[i] = (uint16_t)((tmp_b8[i >> 3] >> (i & 7u)) & 1u);
        return 1;
    }
    if (in[0] != PL_ANS || len < 13u + 4u * LANES + 2u) return 0;
    unsigned bsz = rd16(in + 1);
    unsigned h3 = rd16(in + 3);
    unsigned ent = h3 & 16383u, use12 = (h3 >> 14) & 1u, wide = h3 >> 15;
    unsigned sc = use12 ? 12u : 11u, sl = 1u << sc;
    uint32_t nw = rd32(in + 5), ne = rd32(in + 9);
    if (ent < 2u || ent > KEEP + 2u || ne > n ||
        len != 13u + bsz + 4u * LANES + 2u * ((size_t)nw + ne) + 2u) return 0;
    const uint8_t *bp = in + 13, *bend = in + 13 + bsz;
    unsigned sum = 0, has_esc = 0;
    unsigned esc_sym = wide ? UINT16_MAX : ESC;
    unsigned can32 = (sc == 11u);
    int prev = -1;
    for (unsigned j = 0; j < ent; ++j) {
        uint32_t d;
        if (!get_vu(&bp, bend, &d)) return 0;
        prev = prev + 1 + (int)d;
        if (prev > 65535 || (!wide && prev > ESC)) return 0;
        P->symbols[j] = (uint32_t)prev;
        if ((unsigned)prev != esc_sym && (unsigned)prev >= 1023u) can32 = 0;
    }
    if (can32) {
        for (unsigned j = 0; j < ent; ++j) {
            uint32_t f;
            if (j + 1u < ent) {
                if (!get_vu(&bp, bend, &f)) return 0;
                ++f;
                if (f >= sl - sum) return 0;
            } else f = sl - sum;
            unsigned s = P->symbols[j];
            unsigned s32 = (s == esc_sym) ? 1023u : s;
            uint32_t base = s32 | ((f - 1u) << 10);
            unsigned k = 0;
#if OES6_AVX512
            const __m512i step16 = _mm512_setr_epi32(0, 1<<21, 2<<21, 3<<21, 4<<21, 5<<21, 6<<21, 7<<21,
                                                     8<<21, 9<<21, 10<<21, 11<<21, 12<<21, 13<<21, 14<<21, 15<<21);
            const __m512i inc16 = _mm512_set1_epi32(16 << 21);
            __m512i cur = _mm512_add_epi32(_mm512_set1_epi32((int)base), step16);
            for (; k + 16u <= f; k += 16u) {
                _mm512_storeu_si512(P->table32 + sum + k, cur);
                cur = _mm512_add_epi32(cur, inc16);
            }
#endif
            for (; k < f; ++k) P->table32[sum + k] = base | (k << 21);
            sum += f;
            has_esc |= (s == esc_sym);
        }
    } else {
        for (unsigned j = 0; j < ent; ++j) {
            uint32_t f;
            if (j + 1u < ent) {
                if (!get_vu(&bp, bend, &f)) return 0;
                ++f;
                if (f >= sl - sum) return 0;
            } else f = sl - sum;
            unsigned s = P->symbols[j];
            uint64_t base = (uint64_t)s | ((uint64_t)(f - 1u) << 16);
            unsigned k = 0;
#if OES6_AVX512
            const __m512i step8 = _mm512_setr_epi64(0, 1LL<<32, 2LL<<32, 3LL<<32, 4LL<<32, 5LL<<32, 6LL<<32, 7LL<<32);
            const __m512i inc8 = _mm512_set1_epi64(8LL << 32);
            __m512i cur = _mm512_add_epi64(_mm512_set1_epi64((long long)base), step8);
            for (; k + 8u <= f; k += 8u) {
                _mm512_storeu_si512(P->table + sum + k, cur);
                cur = _mm512_add_epi64(cur, inc8);
            }
#endif
            for (; k < f; ++k) P->table[sum + k] = base | ((uint64_t)k << 32);
            sum += f;
            has_esc |= (s == esc_sym);
        }
    }
    if (bp != bend || sum != sl) return 0;
    P->wide = wide; P->has_escape = has_esc; P->scale = sc; P->pack32 = can32;
    P->head = bend;
    P->word = bend + 4u * LANES;
    P->wend = P->word + 2u * nw;
    P->lit = P->wend;
    P->lend = P->lit + 2u * ne;
    P->out = out;
    return 2;
}

static int plane_begin(const uint8_t *in, size_t len, uint16_t *out, unsigned n, PlaneDec *P, uint16_t *tmp_b8) {
    P->split = 0;
    P->out = out;
    if (len && in[0] == PL_SPLIT) {
        if (len < 3u || (in[1] != 1u && in[1] != 2u && in[1] != 4u)) return 0;
        unsigned bits = in[1], per = 8u / bits;
        size_t pk = (n + per - 1u) / per;
        if (len <= 2u + pk || in[2] == PL_SPLIT) return 0;
        int r = plane_prepare_inner(in + 2, len - 2u - pk, out, n, P, tmp_b8);
        if (!r) return 0;
        P->split = bits;
        P->low = in + len - pk;
        P->out = out;
        if (r == 1) { split_finish(P, n); return 1; }
        return 2;
    }
    return plane_prepare_inner(in, len, out, n, P, tmp_b8);
}

static inline void ans_init_state(PlaneDec *P) {
    memcpy(P->st, P->head, sizeof(P->st));
    P->done = 0;
}

static int ans_step_multi(PlaneDec *const *Q, unsigned k, unsigned chunk) {
    unsigned n16 = chunk & ~(LANES - 1u);
    if (k == 0 || n16 == 0) return 1;
#if OES6_AVX512
    const __m512i kmask = _mm512_set1_epi32(0xffff);
    const __m512i low = _mm512_set1_epi32(1 << 16);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i m11 = _mm512_set1_epi32(2047);
    const __m512i m10 = _mm512_set1_epi32(1023);
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    __m512i v[4];
    const uint8_t *word[4], *lit[4];
    uint16_t *dst[4];
    unsigned all32 = 1u;
    for (unsigned d = 0; d < k; ++d) {
        v[d] = _mm512_loadu_si512(Q[d]->st);
        word[d] = Q[d]->word;
        lit[d] = Q[d]->lit;
        dst[d] = Q[d]->out + Q[d]->done;
        all32 &= Q[d]->pack32;
    }
    if (all32) {
        for (unsigned i = 0; i < n16; i += LANES) {
            for (unsigned d = 0; d < k; ++d) {
                PlaneDec *P = Q[d];
                __m512i slot = _mm512_and_si512(v[d], m11);
                __m512i te = _mm512_i32gather_epi32(slot, (const void *)P->table32, 4);
                __m512i sym = _mm512_and_si512(te, m10);
                __m512i f = _mm512_add_epi32(one, _mm512_and_si512(_mm512_srli_epi32(te, 10), m11));
                __m512i item = _mm512_srli_epi32(te, 21);
                if (P->has_escape) {
                    __mmask16 em = _mm512_cmpeq_epi32_mask(sym, m10);
                    if (em) {
                        unsigned ec = (unsigned)__builtin_popcount((unsigned)em);
                        if ((size_t)(P->lend - lit[d]) < 2u * ec) return 0;
                        __m256i raw = _mm256_maskz_expandloadu_epi16(em, lit[d]);
                        lit[d] += 2u * ec;
                        sym = _mm512_mask_mov_epi32(sym, em, _mm512_cvtepu16_epi32(raw));
                    }
                }
                _mm256_storeu_si256((__m256i *)(dst[d] + i), _mm512_cvtepi32_epi16(sym));
                __m512i nv = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srli_epi32(v[d], 11)), item);
                __mmask16 m = _mm512_cmplt_epu32_mask(nv, low);
                unsigned c = (unsigned)__builtin_popcount((unsigned)m);
                if ((size_t)(P->wend - word[d]) < 2u * c) return 0;
                __m256i fill = _mm256_maskz_expandloadu_epi16(m, word[d]);
                word[d] += 2u * c;
                v[d] = _mm512_mask_or_epi32(nv, m, _mm512_slli_epi32(nv, 16), _mm512_cvtepu16_epi32(fill));
            }
        }
    } else {
        __m512i mask_v[4];
        __m128i sh_v[4];
        for (unsigned d = 0; d < k; ++d) {
            mask_v[d] = _mm512_set1_epi32((int)((1u << Q[d]->scale) - 1u));
            sh_v[d] = _mm_cvtsi32_si128((int)Q[d]->scale);
        }
        for (unsigned i = 0; i < n16; i += LANES) {
            for (unsigned d = 0; d < k; ++d) {
                PlaneDec *P = Q[d];
                if (P->pack32) {
                    __m512i slot = _mm512_and_si512(v[d], m11);
                    __m512i te = _mm512_i32gather_epi32(slot, (const void *)P->table32, 4);
                    __m512i sym = _mm512_and_si512(te, m10);
                    __m512i f = _mm512_add_epi32(one, _mm512_and_si512(_mm512_srli_epi32(te, 10), m11));
                    __m512i item = _mm512_srli_epi32(te, 21);
                    if (P->has_escape) {
                        __mmask16 em = _mm512_cmpeq_epi32_mask(sym, m10);
                        if (em) {
                            unsigned ec = (unsigned)__builtin_popcount((unsigned)em);
                            if ((size_t)(P->lend - lit[d]) < 2u * ec) return 0;
                            __m256i raw = _mm256_maskz_expandloadu_epi16(em, lit[d]);
                            lit[d] += 2u * ec;
                            sym = _mm512_mask_mov_epi32(sym, em, _mm512_cvtepu16_epi32(raw));
                        }
                    }
                    _mm256_storeu_si256((__m256i *)(dst[d] + i), _mm512_cvtepi32_epi16(sym));
                    __m512i nv = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srli_epi32(v[d], 11)), item);
                    __mmask16 m = _mm512_cmplt_epu32_mask(nv, low);
                    unsigned c = (unsigned)__builtin_popcount((unsigned)m);
                    if ((size_t)(P->wend - word[d]) < 2u * c) return 0;
                    __m256i fill = _mm256_maskz_expandloadu_epi16(m, word[d]);
                    word[d] += 2u * c;
                    v[d] = _mm512_mask_or_epi32(nv, m, _mm512_slli_epi32(nv, 16), _mm512_cvtepu16_epi32(fill));
                } else {
                    __m512i slot = _mm512_and_si512(v[d], mask_v[d]);
                    __m512i ga = _mm512_i32gather_epi64(_mm512_castsi512_si256(slot), (const void *)P->table, 8);
                    __m512i gb = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(slot, 1), (const void *)P->table, 8);
                    __m512i lo = _mm512_permutex2var_epi32(ga, even, gb);
                    __m512i item = _mm512_permutex2var_epi32(ga, odd, gb);
                    __m512i f = _mm512_add_epi32(one, _mm512_srli_epi32(lo, 16));
                    __m512i sym = _mm512_and_si512(lo, kmask);
                    if (P->has_escape) {
                        __mmask16 em = _mm512_cmpeq_epi32_mask(sym, _mm512_set1_epi32((int)(P->wide ? UINT16_MAX : ESC)));
                        if (em) {
                            unsigned ec = (unsigned)__builtin_popcount((unsigned)em);
                            if ((size_t)(P->lend - lit[d]) < 2u * ec) return 0;
                            __m256i raw = _mm256_maskz_expandloadu_epi16(em, lit[d]);
                            lit[d] += 2u * ec;
                            sym = _mm512_mask_mov_epi32(sym, em, _mm512_cvtepu16_epi32(raw));
                        }
                    }
                    _mm256_storeu_si256((__m256i *)(dst[d] + i), _mm512_cvtepi32_epi16(sym));
                    __m512i nv = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srl_epi32(v[d], sh_v[d])), item);
                    __mmask16 m = _mm512_cmplt_epu32_mask(nv, low);
                    unsigned c = (unsigned)__builtin_popcount((unsigned)m);
                    if ((size_t)(P->wend - word[d]) < 2u * c) return 0;
                    __m256i fill = _mm256_maskz_expandloadu_epi16(m, word[d]);
                    word[d] += 2u * c;
                    v[d] = _mm512_mask_or_epi32(nv, m, _mm512_slli_epi32(nv, 16), _mm512_cvtepu16_epi32(fill));
                }
            }
        }
    }
    for (unsigned d = 0; d < k; ++d) {
        _mm512_storeu_si512(Q[d]->st, v[d]);
        Q[d]->word = word[d];
        Q[d]->lit = lit[d];
        Q[d]->done += n16;
    }
#else
    for (unsigned d = 0; d < k; ++d) {
        PlaneDec *P = Q[d];
        const uint8_t *word = P->word, *lit = P->lit;
        unsigned esc_sym = P->wide ? UINT16_MAX : ESC;
        unsigned sc = P->scale, sl = 1u << sc;
        unsigned j0 = P->done, j1 = j0 + n16;
        for (unsigned j = j0; j < j1; ++j) {
            unsigned l = j & (LANES - 1u);
            uint32_t sv = P->st[l];
            unsigned sym, f, off;
            if (P->pack32) {
                uint32_t te = P->table32[sv & 2047u];
                sym = te & 1023u; f = ((te >> 10) & 2047u) + 1u; off = te >> 21;
                if (P->has_escape && sym == 1023u) {
                    if ((size_t)(P->lend - lit) < 2u) return 0;
                    sym = rd16(lit); lit += 2;
                }
            } else {
                uint64_t te = P->table[sv & (sl - 1u)];
                sym = (unsigned)(te & 0xffffu); f = (unsigned)((te >> 16) & 0xffffu) + 1u; off = (unsigned)(te >> 32);
                if (P->has_escape && sym == esc_sym) {
                    if ((size_t)(P->lend - lit) < 2u) return 0;
                    sym = rd16(lit); lit += 2;
                }
            }
            P->out[j] = (uint16_t)sym;
            sv = f * (sv >> sc) + off;
            if (sv < (1u << 16)) {
                if ((size_t)(P->wend - word) < 2u) return 0;
                sv = (sv << 16) | rd16(word); word += 2;
            }
            P->st[l] = sv;
        }
        P->word = word; P->lit = lit; P->done = j1;
    }
#endif
    return 1;
}

static int ans_finish_one(PlaneDec *P, unsigned n) {
    const uint8_t *word = P->word, *lit = P->lit;
    unsigned esc_sym = P->wide ? UINT16_MAX : ESC;
    unsigned sc = P->scale, sl = 1u << sc;
    for (unsigned j = P->done; j < n; ++j) {
        unsigned l = j & (LANES - 1u);
        uint32_t sv = P->st[l];
        unsigned sym, f, off;
        if (P->pack32) {
            uint32_t te = P->table32[sv & 2047u];
            sym = te & 1023u; f = ((te >> 10) & 2047u) + 1u; off = te >> 21;
            if (P->has_escape && sym == 1023u) {
                if ((size_t)(P->lend - lit) < 2u) return 0;
                sym = rd16(lit); lit += 2;
            }
        } else {
            uint64_t te = P->table[sv & (sl - 1u)];
            sym = (unsigned)(te & 0xffffu); f = (unsigned)((te >> 16) & 0xffffu) + 1u; off = (unsigned)(te >> 32);
            if (P->has_escape && sym == esc_sym) {
                if ((size_t)(P->lend - lit) < 2u) return 0;
                sym = rd16(lit); lit += 2;
            }
        }
        P->out[j] = (uint16_t)sym;
        sv = f * (sv >> sc) + off;
        if (sv < (1u << 16)) {
            if ((size_t)(P->wend - word) < 2u) return 0;
            sv = (sv << 16) | rd16(word); word += 2;
        }
        P->st[l] = sv;
    }
    P->word = word; P->lit = lit; P->done = n;
    if (word != P->wend || lit != P->lend) return 0;
    if (P->split) split_finish(P, n);
    return 1;
}

static int ans_run_multi(PlaneDec *const *Q, unsigned k, unsigned n) {
    if (k == 0) return 1;
    for (unsigned d = 0; d < k; ++d) ans_init_state(Q[d]);
    if (!ans_step_multi(Q, k, n)) return 0;
    for (unsigned d = 0; d < k; ++d) if (!ans_finish_one(Q[d], n)) return 0;
    return 1;
}

static int decode_plane(const uint8_t *in, size_t len, uint16_t *out, unsigned n, PlaneDec *P, uint16_t *tmp_b8) {
    int r = plane_begin(in, len, out, n, P, tmp_b8);
    if (!r) return 0;
    if (r == 1) return 1;
    PlaneDec *Q[1] = { P };
    return ans_run_multi(Q, 1, n);
}

static int decode_bit_plane_u8(const uint8_t *in, size_t len, uint8_t *out, unsigned n, PlaneDec *P, uint16_t *tmp_b8, uint16_t *tmp16) {
    if (len == 0) return 0;
    if (in[0] == PL_CONST) {
        if (len != 3u) return 0;
        uint8_t v = (uint8_t)(rd16(in + 1) & 1u);
        memset(out, v, n);
        return 1;
    }
    if (in[0] == PL_BITMAP) {
        size_t nb = (n + 7u) / 8u;
        if (len != 1u + nb) return 0;
        const uint8_t *bits = in + 1;
        unsigned i = 0;
#if OES6_AVX512
        const __m512i ones = _mm512_set1_epi8(1);
        for (; i + 64u <= n; i += 64u)
            _mm512_storeu_si512(out + i, _mm512_maskz_mov_epi8((__mmask64)rd64(bits + (i >> 3)), ones));
#endif
        for (; i < n; ++i) out[i] = (uint8_t)((bits[i >> 3] >> (i & 7u)) & 1u);
        return 1;
    }
    if (in[0] == PL_BIT8) {
        if (len < 2u) return 0;
        unsigned nb = (n + 7u) / 8u;
        int r = plane_prepare_inner(in + 1, len - 1u, tmp_b8, nb, P, NULL);
        if (!r) return 0;
        if (r == 2 && !ans_run_single_to(P, tmp_b8, nb)) return 0;
        unsigned i = 0;
#if OES6_AVX512
        const __m512i ones = _mm512_set1_epi8(1);
        for (; i + 64u <= n; i += 64u) {
            uint64_t m = 0;
            unsigned b0 = i >> 3;
            for (unsigned k = 0; k < 8u; ++k) m |= (uint64_t)(tmp_b8[b0 + k] & 0xffu) << (8u * k);
            _mm512_storeu_si512(out + i, _mm512_maskz_mov_epi8((__mmask64)m, ones));
        }
#endif
        for (; i < n; ++i) out[i] = (uint8_t)((tmp_b8[i >> 3] >> (i & 7u)) & 1u);
        return 1;
    }
    if (!decode_plane(in, len, tmp16, n, P, tmp_b8)) return 0;
    for (unsigned i = 0; i < n; ++i) out[i] = (uint8_t)(tmp16[i] & 1u);
    return 1;
}

static int decode_bit_plane_u64(const uint8_t *in, size_t len, uint64_t *bits, unsigned n, PlaneDec *P, uint16_t *tmp_b8, uint16_t *tmp16) {
    unsigned nw = (n + 63u) / 64u;
    bits[nw] = 0;
    if (len == 0) return 0;
    if (in[0] == PL_CONST) {
        if (len != 3u) return 0;
        uint64_t fill = (rd16(in + 1) & 1u) ? ~0ULL : 0ULL;
        for (unsigned w = 0; w < nw; ++w) bits[w] = fill;
        return 1;
    }
    if (in[0] == PL_BITMAP) {
        size_t nb = (n + 7u) / 8u;
        if (len != 1u + nb) return 0;
        memset(bits, 0, (size_t)(nw + 1u) * 8u);
        memcpy(bits, in + 1, nb);
        return 1;
    }
    if (in[0] == PL_BIT8) {
        if (len < 2u) return 0;
        unsigned nb = (n + 7u) / 8u;
        int r = plane_prepare_inner(in + 1, len - 1u, tmp_b8, nb, P, NULL);
        if (!r) return 0;
        if (r == 2 && !ans_run_single_to(P, tmp_b8, nb)) return 0;
        memset(bits, 0, (size_t)(nw + 1u) * 8u);
        uint8_t *dst = (uint8_t *)bits;
        for (unsigned i = 0; i < nb; ++i) dst[i] = (uint8_t)tmp_b8[i];
        return 1;
    }
    if (!decode_plane(in, len, tmp16, n, P, tmp_b8)) return 0;
    memset(bits, 0, (size_t)(nw + 1u) * 8u);
    for (unsigned i = 0; i < n; ++i) bits[i >> 6] |= (uint64_t)(tmp16[i] & 1u) << (i & 63u);
    return 1;
}

static size_t encode_ctx_rans(uint8_t *out, const uint16_t *syms, const uint8_t *ctxs, unsigned n, unsigned nctx, unsigned nsym) {
    if (n == 0) { out[0] = 0; return 1; }
    uint32_t *cnt = calloc((size_t)nctx * nsym, sizeof(uint32_t));
    uint16_t *freq = calloc((size_t)nctx * nsym, sizeof(uint16_t));
    uint16_t *start = calloc((size_t)nctx * nsym, sizeof(uint16_t));
    uint32_t *tot = calloc(nctx, sizeof(uint32_t));
    int16_t single[16];
    if (!cnt || !freq || !start || !tot) abort();
    for (unsigned i = 0; i < n; ++i) {
        ++cnt[(size_t)ctxs[i] * nsym + syms[i]];
        ++tot[ctxs[i]];
    }
    size_t at = 0;
    out[at++] = (uint8_t)nctx;
    at += put_vu(out + at, nsym);
    for (unsigned c = 0; c < nctx; ++c) {
        uint32_t *cc = cnt + (size_t)c * nsym;
        uint16_t *ff = freq + (size_t)c * nsym;
        uint16_t *ss = start + (size_t)c * nsym;
        unsigned used = 0, last_s = 0;
        for (unsigned s = 0; s < nsym; ++s) if (cc[s]) { ++used; last_s = s; }
        if (used <= 1u) {
            single[c] = (int16_t)last_s;
            at += put_vu(out + at, 0);
            at += put_vu(out + at, last_s);
            continue;
        }
        single[c] = -1;
        unsigned assigned = 0;
        double inv = (double)CSLOTS / (double)tot[c];
        for (unsigned s = 0; s < nsym; ++s) {
            if (!cc[s]) continue;
            unsigned f = (unsigned)llround((double)cc[s] * inv);
            if (f < 1u) f = 1u;
            if (f >= CSLOTS) f = CSLOTS - 1u;
            ff[s] = (uint16_t)f;
            assigned += f;
        }
        while (assigned > CSLOTS) {
            unsigned pick = 0; double worst = 1e300;
            for (unsigned s = 0; s < nsym; ++s) {
                if (ff[s] <= 1u) continue;
                double loss = (double)cc[s] * log2((double)ff[s] / (double)(ff[s] - 1u));
                if (loss < worst) { worst = loss; pick = s; }
            }
            --ff[pick]; --assigned;
        }
        while (assigned < CSLOTS) {
            unsigned pick = 0; double gain = -1.0;
            for (unsigned s = 0; s < nsym; ++s) {
                if (!ff[s] || ff[s] >= CSLOTS - 1u) continue;
                double g = (double)cc[s] * log2((double)(ff[s] + 1u) / (double)ff[s]);
                if (g > gain) { gain = g; pick = s; }
            }
            ++ff[pick]; ++assigned;
        }
        at += put_vu(out + at, used);
        unsigned sum = 0, seen = 0;
        int prev = -1;
        for (unsigned s = 0; s < nsym; ++s) {
            if (!ff[s]) continue;
            ss[s] = (uint16_t)sum;
            sum += ff[s];
            at += put_vu(out + at, (uint32_t)((int)s - prev - 1));
            prev = (int)s;
        }
        for (unsigned s = 0; s < nsym; ++s) {
            if (!ff[s]) continue;
            if (++seen < used) at += put_vu(out + at, ff[s] - 1u);
        }
    }

    uint16_t *words = malloc(2u * (size_t)(n + 16u) * sizeof(uint16_t));
    if (!words) abort();
    uint16_t *wtail = words + 2u * (size_t)(n + 16u);
    uint32_t st = 1u << 16;
    for (unsigned i = n; i-- > 0;) {
        unsigned c = ctxs[i];
        if (single[c] >= 0) continue;
        unsigned s = syms[i];
        unsigned f = freq[(size_t)c * nsym + s];
        unsigned st0 = start[(size_t)c * nsym + s];
        uint32_t top = (1u << (32 - CSCALE)) * f;
        if (st >= top) { *--wtail = (uint16_t)st; st >>= 16; }
        st = (st / f) * CSLOTS + (st % f) + st0;
    }
    size_t nw = (size_t)((words + 2u * (size_t)(n + 16u)) - wtail);
    at += put_vu(out + at, (uint32_t)nw);
    wr32(out + at, st); at += 4;
    memcpy(out + at, wtail, 2u * nw); at += 2u * nw;
    wr16(out + at, 0); at += 2;
    free(words); free(cnt); free(freq); free(start); free(tot);
    return at;
}

typedef struct {
    uint32_t tbl[16][CSLOTS];
    int16_t single[16];
    unsigned nctx;
    uint32_t st;
    const uint8_t *wp, *wend;
} CtxRansDec;

static int ctx_rans_init(const uint8_t *in, size_t len, CtxRansDec *D) {
    if (len < 2u) return 0;
    const uint8_t *p = in, *end = in + len;
    unsigned nctx = *p++;
    uint32_t nsym = 0;
    if (!get_vu(&p, end, &nsym) || nctx == 0 || nctx > 16u || nsym == 0 || nsym > 256u) return 0;
    D->nctx = nctx;
    uint32_t syms[256];
    for (unsigned c = 0; c < nctx; ++c) {
        uint32_t used = 0;
        if (!get_vu(&p, end, &used)) return 0;
        if (used == 0) {
            uint32_t ls = 0;
            if (!get_vu(&p, end, &ls) || ls >= nsym) return 0;
            D->single[c] = (int16_t)ls;
            continue;
        }
        if (used > nsym) return 0;
        D->single[c] = -1;
        int prev = -1;
        for (unsigned j = 0; j < used; ++j) {
            uint32_t d;
            if (!get_vu(&p, end, &d)) return 0;
            prev = prev + 1 + (int)d;
            if (prev >= (int)nsym) return 0;
            syms[j] = (uint32_t)prev;
        }
        unsigned sum = 0;
        uint32_t *row = D->tbl[c];
        for (unsigned j = 0; j < used; ++j) {
            uint32_t f;
            if (j + 1u < used) {
                if (!get_vu(&p, end, &f)) return 0;
                ++f;
                if (f >= CSLOTS - sum) return 0;
            } else f = CSLOTS - sum;
            uint32_t base = syms[j] | ((f - 1u) << 10);
            for (unsigned k = 0; k < f; ++k) row[sum + k] = base | (k << 20);
            sum += f;
        }
        if (sum != CSLOTS) return 0;
    }
    uint32_t nw;
    if (!get_vu(&p, end, &nw) || (size_t)(end - p) != 4u + 2u * (size_t)nw + 2u) return 0;
    D->st = rd32(p); p += 4;
    D->wp = p;
    D->wend = p + 2u * (size_t)nw;
    return 1;
}

static inline unsigned ctx_rans_get(CtxRansDec *D, unsigned c) {
    if (D->single[c] >= 0) return (unsigned)D->single[c];
    uint32_t st = D->st;
    uint32_t e = D->tbl[c][st & (CSLOTS - 1u)];
    unsigned sym = e & 1023u;
    unsigned f = ((e >> 10) & 1023u) + 1u;
    unsigned off = e >> 20;
    st = f * (st >> CSCALE) + off;
    uint32_t need = (st < (1u << 16)) & (D->wp < D->wend);
    uint32_t ren = (st << 16) | rd16(D->wp);
    D->st = need ? ren : st;
    D->wp += need * 2u;
    return sym;
}

static size_t encode_bin_rans(uint8_t *out, const uint8_t *bits, const uint8_t *ctxs, unsigned n, unsigned nctx) {
    uint32_t cnt[64][2] = {{0}};
    uint16_t prob[64];
    for (unsigned i = 0; i < n; ++i) ++cnt[ctxs[i]][bits[i] & 1u];
    for (unsigned c = 0; c < nctx; ++c) {
        uint32_t tot = cnt[c][0] + cnt[c][1];
        if (!tot) { prob[c] = 2048u; continue; }
        unsigned p1 = (unsigned)llround((double)cnt[c][1] * (double)BSLOTS / (double)tot);
        if (p1 < 1u) p1 = 1u;
        if (p1 > BSLOTS - 1u) p1 = BSLOTS - 1u;
        prob[c] = (uint16_t)p1;
    }
    uint16_t *words = malloc((size_t)(n + 16u) * sizeof(uint16_t));
    if (!words) abort();
    uint16_t *wtail = words + (size_t)(n + 16u);
    uint32_t st = 1u << 16;
    for (unsigned i = n; i-- > 0;) {
        unsigned c = ctxs[i], b = bits[i] & 1u;
        uint32_t p1 = prob[c];
        uint32_t f = b ? p1 : (BSLOTS - p1);
        uint32_t st0 = b ? 0u : p1;
        if (st >= ((1u << (32 - BSCALE)) * f)) { *--wtail = (uint16_t)st; st >>= 16; }
        st = (st / f) * BSLOTS + (st % f) + st0;
    }
    size_t nw = (size_t)((words + (size_t)(n + 16u)) - wtail);
    size_t at = 0;
    out[at++] = (uint8_t)nctx;
    memcpy(out + at, prob, 2u * nctx); at += 2u * nctx;
    at += put_vu(out + at, (uint32_t)nw);
    wr32(out + at, st); at += 4;
    memcpy(out + at, wtail, 2u * nw); at += 2u * nw;
    wr16(out + at, 0); at += 2;
    free(words);
    return at;
}

typedef struct {
    uint16_t prob[64];
    unsigned nctx;
    uint32_t st;
    const uint8_t *wp, *wend;
} BinRansDec;

static int bin_rans_init(const uint8_t *in, size_t len, BinRansDec *D) {
    if (len < 1u) return 0;
    const uint8_t *p = in, *end = in + len;
    unsigned nctx = *p++;
    if (nctx == 0 || nctx > 64u || (size_t)(end - p) < 2u * nctx) return 0;
    D->nctx = nctx;
    memcpy(D->prob, p, 2u * nctx); p += 2u * nctx;
    uint32_t nw;
    if (!get_vu(&p, end, &nw) || (size_t)(end - p) != 4u + 2u * (size_t)nw + 2u) return 0;
    D->st = rd32(p); p += 4;
    D->wp = p;
    D->wend = p + 2u * (size_t)nw;
    return 1;
}

static inline unsigned bin_rans_get(BinRansDec *D, unsigned c) {
    uint32_t p1 = D->prob[c];
    uint32_t st = D->st;
    uint32_t slot = st & (BSLOTS - 1u);
    uint32_t bit = slot < p1;
    uint32_t f = bit ? p1 : (BSLOTS - p1);
    uint32_t off = bit ? slot : (slot - p1);
    st = f * (st >> BSCALE) + off;
    uint32_t need = (st < (1u << 16)) & (D->wp < D->wend);
    uint32_t ren = (st << 16) | rd16(D->wp);
    D->st = need ? ren : st;
    D->wp += need * 2u;
    return bit;
}

static inline uint64_t dilate8x8_nbr(const uint64_t *tm, unsigned tx, unsigned ty, unsigned TW, unsigned TH) {
    uint64_t m = tm[(size_t)ty * TW + tx];
    const uint64_t nc0 = 0xfefefefefefefefeULL;
    const uint64_t nc7 = 0x7f7f7f7f7f7f7f7fULL;
    const uint64_t c0  = 0x0101010101010101ULL;
    const uint64_t c7  = 0x8080808080808080ULL;
    uint64_t h = m | ((m & nc0) >> 1) | ((m & nc7) << 1);
    if (tx > 0)      h |= (tm[(size_t)ty * TW + (tx - 1)] & c7) >> 7;
    if (tx + 1 < TW) h |= (tm[(size_t)ty * TW + (tx + 1)] & c0) << 7;
    uint64_t v = h | (h >> 8) | (h << 8);
    if (ty > 0) {
        uint64_t up = tm[(size_t)(ty - 1) * TW + tx];
        uint64_t uh = up | ((up & nc0) >> 1) | ((up & nc7) << 1);
        v |= (uh >> 56);
    }
    if (ty + 1 < TH) {
        uint64_t dn = tm[(size_t)(ty + 1) * TW + tx];
        uint64_t dh = dn | ((dn & nc0) >> 1) | ((dn & nc7) << 1);
        v |= (dh << 56);
    }
    return v;
}

static const uint8_t POP8[65] = {
    0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,5,5,
    6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,
    7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7
};

static inline unsigned rank64_wf(unsigned v, uint64_t mh, uint64_t mw_raw, unsigned wf_first, unsigned *out_ctx) {
    uint64_t m0 = wf_first ? (mw_raw & ~mh) : mh;
    uint64_t m1 = wf_first ? mh : (mw_raw & ~mh);
    uint64_t m2 = ~(m0 | m1);
    uint64_t bit = 1ULL << v;
    uint64_t below = bit - 1ULL;
    unsigned c0 = (unsigned)__builtin_popcountll(m0);
    if (out_ctx) *out_ctx = POP8[c0];
    if (m0 & bit) return (unsigned)__builtin_popcountll(m0 & below);
    if (m1 & bit) return c0 + (unsigned)__builtin_popcountll(m1 & below);
    return (unsigned)__builtin_popcountll(m0 | m1) + (unsigned)__builtin_popcountll(m2 & below);
}

static inline unsigned unrank64_wf(unsigned r, uint64_t mh, uint64_t mw_raw, unsigned wf_first) {
    uint64_t m0 = wf_first ? (mw_raw & ~mh) : mh;
    uint64_t m1 = wf_first ? mh : (mw_raw & ~mh);
    uint64_t m2 = ~(m0 | m1);
    unsigned c0 = (unsigned)__builtin_popcountll(m0);
    unsigned c1 = (unsigned)__builtin_popcountll(m1);
    unsigned c01 = c0 + c1;
    uint64_t mask = (r < c0) ? m0 : ((r < c01) ? m1 : m2);
    unsigned idx  = (r < c0) ? r  : ((r < c01) ? (r - c0) : (r - c01));
#if defined(__BMI2__)
    return (unsigned)__builtin_ctzll(_pdep_u64(1ULL << idx, mask));
#else
    while (idx--) mask &= mask - 1ULL;
    return (unsigned)__builtin_ctzll(mask);
#endif
}

static inline unsigned pol_ctx64_padded(
    const uint8_t *psurf, unsigned stride,
    unsigned x, unsigned y, uint8_t ct,
    unsigned dt0, unsigned sy, unsigned px, unsigned pp,
    unsigned *base_pred)
{
    const uint8_t *cp = psurf + (size_t)(y + 1u) * stride + (x + 1u);
    if (dt0 && sy) {
        *base_pred = pp;
        if (x == px) return 0u;
        if (x > px && x <= px + 12u) return 1u;
        if (x > px) return 2u;
        return 3u;
    }
    uint8_t sv = cp[0];
    uint8_t n0 = cp[-1], n1 = cp[1], n2 = cp[-(int)stride], n3 = cp[(int)stride];
    uint8_t n4 = cp[-(int)stride - 1], n5 = cp[-(int)stride + 1], n6 = cp[(int)stride - 1], n7 = cp[(int)stride + 1];
    unsigned best_d = 99u, best_p = pp;
    int nv = 0;
    const uint8_t nb[8] = { n0, n1, n2, n3, n4, n5, n6, n7 };
    for (int k = 0; k < 8; ++k) {
        uint8_t v = nb[k];
        if (v) {
            unsigned d = (unsigned)(ct - (v & 31u));
            unsigned vp = (v >> 5) & 1u;
            if (d < best_d) { best_d = d; best_p = vp; }
            if (d <= 8u) nv += vp ? 1 : -1;
        }
    }
    unsigned ds = sv ? (unsigned)(ct - (sv & 31u)) : 99u;
    if (sv && ds <= best_d) {
        unsigned sp = (sv >> 5) & 1u;
        unsigned fl = (sv >> 6) & 1u;
        *base_pred = sp;
        unsigned ab = ds < 2u ? 0u : (ds < 6u ? 1u : (ds < 14u ? 2u : 3u));
        unsigned nv3 = (nv == 0) ? 1u : (((nv > 0) == (int)sp) ? 2u : 0u);
        return 4u + (ab * 2u + fl) * 3u + nv3;
    }
    if (best_d < 99u) {
        *base_pred = best_p;
        unsigned ab = best_d < 2u ? 0u : (best_d < 6u ? 1u : (best_d < 14u ? 2u : 3u));
        unsigned st = (abs(nv) >= 3 && ((nv > 0) == (int)best_p)) ? 2u : ((abs(nv) >= 1 && ((nv > 0) == (int)best_p)) ? 1u : 0u);
        unsigned sp_ag = sv ? ((((sv >> 5) & 1u) == best_p) ? 1u : 2u) : 0u;
        return 28u + (ab * 3u + st) * 3u + sp_ag;
    }
    *base_pred = pp;
    return 60u + (sy ? 2u : 0u) + (dt0 ? 1u : 0u);
}

static inline uint64_t take_bits_u64(const uint64_t *bits, unsigned pos, unsigned k) {
    if (!k) return 0;
    unsigned w = pos >> 6, sh = pos & 63u;
    uint64_t v = bits[w] >> sh;
    if (sh) v |= bits[w + 1u] << (64u - sh);
    return k == 64u ? v : v & ((1ULL << k) - 1ULL);
}

static inline uint64_t deposit_u64(uint64_t v, uint64_t m) {
#if defined(__BMI2__)
    return _pdep_u64(v, m);
#else
    uint64_t r = 0;
    for (uint64_t b = 1; m; b <<= 1) { if (v & b) r |= m & -m; m &= m - 1ULL; }
    return r;
#endif
}

typedef struct {
    PlaneDec P[4];
    CtxRansDec CR1, CR2;
    BinRansDec BR;
    uint16_t tmp_b8[BLK / 8 + 32];
    uint16_t dt_s[BLK + 16], x_a[BLK + 16], y_a[BLK + 16], p_a[BLK + 16];
    uint16_t s1[BLK + 16], s2[BLK + 16], s3[BLK + 16], s4[BLK + 16];
    int16_t d1[BLK + 16], d2[BLK + 16];
    uint8_t u8_a[BLK + 64], u8_b[BLK + 64], u8_c[BLK + 64], u8_d[BLK + 64];
    uint8_t u8_e[BLK + 64], u8_f[BLK + 64], u8_g[BLK + 64], u8_h[BLK + 64];
    uint16_t s5[BLK + 16], s6[BLK + 16];
    uint32_t rcnt[4096], roff[4096], rcur[4096];
    uint64_t row6[2048];
    uint8_t row_map[4096];
    uint32_t *psurf32;
    size_t ps32_cap;
    uint64_t *wf_buf;
    size_t wf_cap;
    uint32_t wf_th0[514], wf_th1[514], wf_tw0[4098], wf_tw1[4098], wf_tl0[32770], wf_tl1[32770];
    uint64_t t_a[BLK + 16];
    uint64_t b64_0[BLK / 64 + 4], b64_1[BLK / 64 + 4], b64_2[BLK / 64 + 4];
    uint16_t touch_c[BLK], touch_p[BLK], touch64_c[BLK], touch64_p[BLK];
    uint32_t lut_W, lut_H;
    uint16_t *lut_x[4], *lut_y[4];
    uint8_t *lut_b8, *lut_b16;
    uint8_t *psurf1, *cell_buf;
    uint64_t *m8_c, *m8_p, *m64_c, *m64_p;
    uint64_t mru[65536];
    size_t ps1_cap, cell_cap, m8_cap, m64_cap;
} DecWS;


static size_t encode_ctx_planes(uint8_t *out, const uint16_t *sym, const uint8_t *ctx, unsigned n, unsigned nctx, int allow_split, int level, uint8_t *pl_tmp) {
    uint32_t cnt[32] = {0}, off[32] = {0}, cur[32] = {0};
    for (unsigned i = 0; i < n; ++i) ++cnt[ctx[i]];
    uint32_t acc = 0;
    for (unsigned c = 0; c < nctx; ++c) { off[c] = acc; cur[c] = acc; acc += cnt[c]; }
    uint16_t *sub = malloc((size_t)(n ? n : 1u) * 2u);
    if (!sub) abort();
    for (unsigned i = 0; i < n; ++i) sub[cur[ctx[i]]++] = sym[i];
    size_t at = 0;
    for (unsigned c = 0; c < nctx; ++c) {
        at += put_vu(out + at, cnt[c]);
        if (cnt[c]) {
            size_t l = encode_plane_lv(pl_tmp, sub + off[c], cnt[c], allow_split, level);
            at += put_blob(out + at, pl_tmp, l);
        }
    }
    free(sub);
    return at;
}

static int decode_ctx_planes(const uint8_t **pp, const uint8_t *end, unsigned n, unsigned nctx, uint16_t *dst, uint32_t *cnt, uint32_t *off, DecWS *ws) {
    const uint8_t *p = *pp;
    uint32_t acc = 0;
    for (unsigned c = 0; c < nctx; ++c) {
        if (!get_vu(&p, end, &cnt[c]) || cnt[c] > n - acc) return 0;
        off[c] = acc;
        if (cnt[c]) {
            const uint8_t *b; size_t l;
            if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, dst + acc, cnt[c], &ws->P[0], ws->tmp_b8)) return 0;
        }
        acc += cnt[c];
    }
    if (acc != n) return 0;
    *pp = p;
    return 1;
}

static size_t encode_bin_q8(uint8_t *out, const uint8_t *bit, const uint8_t *ctx, unsigned n, unsigned nctx, int level, uint8_t *pl_tmp) {
    static const double edges[7] = { 0.006, 0.020, 0.050, 0.110, 0.200, 0.310, 0.420 };
    uint32_t c0[256] = {0}, c1[256] = {0};
    for (unsigned i = 0; i < n; ++i) {
        if (bit[i]) ++c1[ctx[i]]; else ++c0[ctx[i]];
    }
    uint8_t qmap[256];
    uint32_t bcnt[8] = {0}, boff[8] = {0}, bcur[8] = {0};
    for (unsigned c = 0; c < nctx; ++c) {
        uint32_t t = c0[c] + c1[c];
        if (!t) { qmap[c] = 0; continue; }
        unsigned maj = (c1[c] >= c0[c]) ? 1u : 0u;
        uint32_t err = maj ? c0[c] : c1[c];
        double pe = (double)err / (double)t;
        unsigned b = 0;
        while (b < 7u && pe > edges[b]) ++b;
        qmap[c] = (uint8_t)((maj << 3) | b);
        bcnt[b] += t;
    }
    uint32_t acc = 0;
    for (unsigned b = 0; b < 8u; ++b) { boff[b] = acc; bcur[b] = acc; acc += bcnt[b]; }
    uint16_t *eb = malloc((size_t)(n ? n : 1u) * 2u);
    if (!eb) abort();
    for (unsigned i = 0; i < n; ++i) {
        unsigned qm = qmap[ctx[i]];
        eb[bcur[qm & 7u]++] = (uint16_t)(bit[i] ^ (qm >> 3));
    }
    size_t at = 0;
    memcpy(out + at, qmap, nctx); at += nctx;
    for (unsigned b = 0; b < 8u; ++b) {
        at += put_vu(out + at, bcnt[b]);
        if (bcnt[b]) {
            size_t l = encode_plane_lv(pl_tmp, eb + boff[b], bcnt[b], 0, level);
            at += put_blob(out + at, pl_tmp, l);
        }
    }
    free(eb);
    return at;
}

static int decode_bin_q8(const uint8_t **pp, const uint8_t *end, unsigned n, unsigned nctx, uint8_t *qmap, uint8_t *eb[8], uint32_t cnt[8], DecWS *ws) {
    const uint8_t *p = *pp;
    if ((size_t)(end - p) < nctx) return 0;
    memcpy(qmap, p, nctx); p += nctx;
    for (unsigned c = 0; c < nctx; ++c) if ((qmap[c] & 0xf0u) != 0u) return 0;
    uint32_t acc = 0;
    for (unsigned b = 0; b < 8u; ++b) {
        if (!get_vu(&p, end, &cnt[b]) || cnt[b] > n - acc) return 0;
        acc += cnt[b];
        if (cnt[b]) {
            const uint8_t *bl; size_t ll;
            if (!get_blob(&p, end, &bl, &ll) || !decode_bit_plane_u8(bl, ll, eb[b], cnt[b], &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
        }
        eb[b][cnt[b]] = 0;
    }
    if (acc != n) return 0;
    *pp = p;
    return 1;
}

static int g_mtf32_ready = 0;
static uint16_t g_mtf32_perm[32][32] __attribute__((aligned(64)));
static uint16_t g_mtf32_shift1[32] __attribute__((aligned(64)));

static void init_mtf32_tables(void) {
    if (g_mtf32_ready) return;
    for (unsigned s = 0; s < 32u; ++s) {
        g_mtf32_perm[s][0] = (uint16_t)s;
        for (unsigned i = 1u; i <= s; ++i) g_mtf32_perm[s][i] = (uint16_t)(i - 1u);
        for (unsigned i = s + 1u; i < 32u; ++i) g_mtf32_perm[s][i] = (uint16_t)i;
    }
    g_mtf32_shift1[0] = 0;
    for (unsigned i = 1u; i < 32u; ++i) g_mtf32_shift1[i] = (uint16_t)(i - 1u);
    g_mtf32_ready = 1;
}

static const uint64_t MTF10_LO[7] = {
    0ULL, 0x3ffULL, 0xfffffULL, 0x3fffffffULL, 0xffffffffffULL, 0x3ffffffffffffULL, 0x3ffffffffffffULL
};
static const uint8_t SH10[7] = { 0, 10, 20, 30, 40, 50, 0 };

static inline int decode_instream_mtf6(
    const uint16_t * restrict syms, const uint16_t * restrict ys, const uint16_t * restrict miss_x,
    unsigned m, uint32_t n_mx, uint32_t W, uint32_t H, uint64_t * restrict row6, uint16_t * restrict out_x) {
    unsigned bad = 0;
    uint32_t j = 0;
#if OES6_AVX512
    const __m512i Wv = _mm512_set1_epi16((short)W);
    __mmask32 bm = 0;
    for (; j + 32u <= n_mx; j += 32u) bm |= _mm512_cmpge_epu16_mask(_mm512_loadu_si512(miss_x + j), Wv);
    if (bm) bad = 1u;
#endif
    for (; j < n_mx; ++j) if (miss_x[j] >= W) bad = 1u;
    if (bad) return 0;
    memset(row6, 0xff, (size_t)H * 8u);
    uint32_t im = 0;
    for (unsigned i = 0; i < m; ++i) {
        unsigned y = ys[i], a = syms[i];
        unsigned b = (a == 6u);
        uint64_t mv = row6[y];
        uint16_t v = b ? miss_x[im] : (uint16_t)((mv >> SH10[a]) & 0x3ffu);
        im += b;
        uint64_t l = MTF10_LO[a];
        row6[y] = (mv & ~((l << 10) | 0x3ffULL)) | ((mv & l) << 10) | (uint64_t)v;
        out_x[i] = v;
    }
    return im == n_mx;
}

static inline void decode_mtf6_y(const uint16_t *syms, unsigned cnt, const uint16_t *miss_y, uint32_t n_my, uint32_t H, uint16_t *out, unsigned *bad_flag) {
    uint64_t m = ~0ULL;
    unsigned im = 0;
    for (unsigned j = 0; j < cnt; ++j) {
        unsigned a = syms[j];
        unsigned h = (a < 6u);
        uint16_t cy = miss_y[im];
        im += (h ^ 1u);
        unsigned kk = h ? a : 6u;
        uint16_t v = h ? (uint16_t)((m >> (kk * 10u)) & 0x3ffu) : cy;
        uint64_t lm = MTF10_LO[kk];
        m = (m & ~((lm << 10) | 0x3ffULL)) | ((m & lm) << 10) | (uint64_t)v;
        if (v >= H) *bad_flag = 1u;
        out[j] = v;
    }
    if (im != n_my) *bad_flag = 1u;
}

static inline void decode_mtf6_x_rows4(
    const uint16_t *syms_all, const int16_t *miss_dx,
    const uint32_t *roff, const uint32_t *rcnt, const uint32_t *rmiss_off,
    unsigned H, uint32_t W, uint16_t *out_all, unsigned *bad_flag) {
    unsigned act[2048], nact = 0;
    for (unsigned y = 0; y < H; ++y) if (rcnt[y]) act[nact++] = y;
    unsigned k = 0;
    for (; k + 4u <= nact; k += 4u) {
        unsigned y0 = act[k], y1 = act[k+1], y2 = act[k+2], y3 = act[k+3];
        const uint16_t *s0 = syms_all + roff[y0], *s1 = syms_all + roff[y1], *s2 = syms_all + roff[y2], *s3 = syms_all + roff[y3];
        uint16_t *o0 = out_all + roff[y0], *o1 = out_all + roff[y1], *o2 = out_all + roff[y2], *o3 = out_all + roff[y3];
        uint32_t c0 = rcnt[y0], c1 = rcnt[y1], c2 = rcnt[y2], c3 = rcnt[y3];
        uint32_t im0 = rmiss_off[y0], im1 = rmiss_off[y1], im2 = rmiss_off[y2], im3 = rmiss_off[y3];
        uint32_t mn = c0 < c1 ? c0 : c1; if (c2 < mn) mn = c2; if (c3 < mn) mn = c3;
        uint64_t m0 = ~0ULL, m1 = ~0ULL, m2 = ~0ULL, m3 = ~0ULL;
        uint16_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        for (uint32_t j = 0; j < mn; ++j) {
            unsigned a0 = s0[j], a1 = s1[j], a2 = s2[j], a3 = s3[j];
            unsigned h0 = (a0 >= 9u) & (a0 < 15u), h1 = (a1 >= 9u) & (a1 < 15u), h2 = (a2 >= 9u) & (a2 < 15u), h3 = (a3 >= 9u) & (a3 < 15u);
            unsigned b0 = (a0 == 15u), b1 = (a1 == 15u), b2 = (a2 == 15u), b3 = (a3 == 15u);
            uint16_t cx0 = (uint16_t)((int)p0 + (b0 ? (int)miss_dx[im0] : ((int)a0 - 4))); im0 += b0;
            uint16_t cx1 = (uint16_t)((int)p1 + (b1 ? (int)miss_dx[im1] : ((int)a1 - 4))); im1 += b1;
            uint16_t cx2 = (uint16_t)((int)p2 + (b2 ? (int)miss_dx[im2] : ((int)a2 - 4))); im2 += b2;
            uint16_t cx3 = (uint16_t)((int)p3 + (b3 ? (int)miss_dx[im3] : ((int)a3 - 4))); im3 += b3;
            unsigned k0 = h0 ? (a0 - 9u) : 6u, k1 = h1 ? (a1 - 9u) : 6u, k2 = h2 ? (a2 - 9u) : 6u, k3 = h3 ? (a3 - 9u) : 6u;
            p0 = h0 ? (uint16_t)((m0 >> (k0 * 10u)) & 0x3ffu) : cx0;
            p1 = h1 ? (uint16_t)((m1 >> (k1 * 10u)) & 0x3ffu) : cx1;
            p2 = h2 ? (uint16_t)((m2 >> (k2 * 10u)) & 0x3ffu) : cx2;
            p3 = h3 ? (uint16_t)((m3 >> (k3 * 10u)) & 0x3ffu) : cx3;
            uint64_t l0 = MTF10_LO[k0], l1 = MTF10_LO[k1], l2 = MTF10_LO[k2], l3 = MTF10_LO[k3];
            m0 = (m0 & ~((l0 << 10) | 0x3ffULL)) | ((m0 & l0) << 10) | p0;
            m1 = (m1 & ~((l1 << 10) | 0x3ffULL)) | ((m1 & l1) << 10) | p1;
            m2 = (m2 & ~((l2 << 10) | 0x3ffULL)) | ((m2 & l2) << 10) | p2;
            m3 = (m3 & ~((l3 << 10) | 0x3ffULL)) | ((m3 & l3) << 10) | p3;
            o0[j] = p0; o1[j] = p1; o2[j] = p2; o3[j] = p3;
        }
        const uint16_t *ss[4] = { s0, s1, s2, s3 }; uint16_t *oo[4] = { o0, o1, o2, o3 };
        uint32_t cc[4] = { c0, c1, c2, c3 }, ii[4] = { im0, im1, im2, im3 };
        uint64_t mm[4] = { m0, m1, m2, m3 }; uint16_t pp[4] = { p0, p1, p2, p3 };
        for (int t = 0; t < 4; ++t) {
            uint64_t m = mm[t]; uint16_t p = pp[t]; uint32_t im = ii[t];
            for (uint32_t j = mn; j < cc[t]; ++j) {
                unsigned a = ss[t][j], h = (a >= 9u) & (a < 15u), b = (a == 15u);
                uint16_t cx = (uint16_t)((int)p + (b ? (int)miss_dx[im] : ((int)a - 4))); im += b;
                unsigned kk = h ? (a - 9u) : 6u;
                p = h ? (uint16_t)((m >> (kk * 10u)) & 0x3ffu) : cx;
                uint64_t lm = MTF10_LO[kk];
                m = (m & ~((lm << 10) | 0x3ffULL)) | ((m & lm) << 10) | p;
                oo[t][j] = p;
            }
        }
    }
    for (; k < nact; ++k) {
        unsigned y = act[k]; const uint16_t *s = syms_all + roff[y]; uint16_t *o = out_all + roff[y];
        uint32_t c = rcnt[y], im = rmiss_off[y]; uint64_t m = ~0ULL; uint16_t p = 0;
        for (uint32_t j = 0; j < c; ++j) {
            unsigned a = s[j], h = (a >= 9u) & (a < 15u), b = (a == 15u);
            uint16_t cx = (uint16_t)((int)p + (b ? (int)miss_dx[im] : ((int)a - 4))); im += b;
            unsigned kk = h ? (a - 9u) : 6u;
            p = h ? (uint16_t)((m >> (kk * 10u)) & 0x3ffu) : cx;
            uint64_t lm = MTF10_LO[kk];
            m = (m & ~((lm << 10) | 0x3ffULL)) | ((m & lm) << 10) | p;
            o[j] = p;
        }
    }
    uint32_t max_x = 0;
    for (unsigned y = 0; y < H; ++y) {
        uint32_t a = roff[y], c = rcnt[y];
        for (uint32_t j = 0; j < c; ++j) if (out_all[a + j] > max_x) max_x = out_all[a + j];
    }
    if (max_x >= W) *bad_flag = 1u;
}

static inline void decode_pure_mtf6_x_rows4(
    const uint16_t *syms_all, const uint16_t *miss_x,
    const uint32_t *roff, const uint32_t *rcnt, const uint32_t *rmiss_off,
    unsigned H, uint32_t W, uint16_t *out_all, unsigned *bad_flag) {
    unsigned act[2048], nact = 0;
    for (unsigned y = 0; y < H; ++y) if (rcnt[y]) act[nact++] = y;
    for (unsigned i = 1u; i < nact; ++i) {
        unsigned key = act[i]; uint32_t kc = rcnt[key];
        unsigned j = i;
        while (j > 0 && rcnt[act[j - 1u]] < kc) { act[j] = act[j - 1u]; --j; }
        act[j] = key;
    }
    unsigned k = 0;
    for (; k + 4u <= nact; k += 4u) {
        unsigned y0 = act[k], y1 = act[k+1], y2 = act[k+2], y3 = act[k+3];
        const uint16_t *s0 = syms_all + roff[y0], *s1 = syms_all + roff[y1], *s2 = syms_all + roff[y2], *s3 = syms_all + roff[y3];
        uint16_t *o0 = out_all + roff[y0], *o1 = out_all + roff[y1], *o2 = out_all + roff[y2], *o3 = out_all + roff[y3];
        uint32_t c0 = rcnt[y0], c1 = rcnt[y1], c2 = rcnt[y2], c3 = rcnt[y3];
        uint32_t im0 = rmiss_off[y0], im1 = rmiss_off[y1], im2 = rmiss_off[y2], im3 = rmiss_off[y3];
        uint32_t mn = c3;
        uint64_t m0 = ~0ULL, m1 = ~0ULL, m2 = ~0ULL, m3 = ~0ULL;
        for (uint32_t j = 0; j < mn; ++j) {
            unsigned a0 = s0[j], a1 = s1[j], a2 = s2[j], a3 = s3[j];
            unsigned b0 = (a0 == 6u), b1 = (a1 == 6u), b2 = (a2 == 6u), b3 = (a3 == 6u);
            uint16_t v0 = b0 ? miss_x[im0] : (uint16_t)((m0 >> (a0 * 10u)) & 0x3ffu); im0 += b0;
            uint16_t v1 = b1 ? miss_x[im1] : (uint16_t)((m1 >> (a1 * 10u)) & 0x3ffu); im1 += b1;
            uint16_t v2 = b2 ? miss_x[im2] : (uint16_t)((m2 >> (a2 * 10u)) & 0x3ffu); im2 += b2;
            uint16_t v3 = b3 ? miss_x[im3] : (uint16_t)((m3 >> (a3 * 10u)) & 0x3ffu); im3 += b3;
            uint64_t l0 = MTF10_LO[a0], l1 = MTF10_LO[a1], l2 = MTF10_LO[a2], l3 = MTF10_LO[a3];
            m0 = (m0 & ~((l0 << 10) | 0x3ffULL)) | ((m0 & l0) << 10) | v0;
            m1 = (m1 & ~((l1 << 10) | 0x3ffULL)) | ((m1 & l1) << 10) | v1;
            m2 = (m2 & ~((l2 << 10) | 0x3ffULL)) | ((m2 & l2) << 10) | v2;
            m3 = (m3 & ~((l3 << 10) | 0x3ffULL)) | ((m3 & l3) << 10) | v3;
            o0[j] = v0; o1[j] = v1; o2[j] = v2; o3[j] = v3;
        }
        const uint16_t *ss[4] = { s0, s1, s2, s3 }; uint16_t *oo[4] = { o0, o1, o2, o3 };
        uint32_t cc[4] = { c0, c1, c2, c3 }, ii[4] = { im0, im1, im2, im3 };
        uint64_t mm[4] = { m0, m1, m2, m3 };
        for (int t = 0; t < 4; ++t) {
            uint64_t m = mm[t]; uint32_t im = ii[t];
            for (uint32_t j = mn; j < cc[t]; ++j) {
                unsigned a = ss[t][j], b = (a == 6u);
                uint16_t v = b ? miss_x[im] : (uint16_t)((m >> (a * 10u)) & 0x3ffu); im += b;
                uint64_t lm = MTF10_LO[a];
                m = (m & ~((lm << 10) | 0x3ffULL)) | ((m & lm) << 10) | v;
                oo[t][j] = v;
            }
        }
    }
    for (; k < nact; ++k) {
        unsigned y = act[k]; const uint16_t *s = syms_all + roff[y]; uint16_t *o = out_all + roff[y];
        uint32_t c = rcnt[y], im = rmiss_off[y]; uint64_t m = ~0ULL;
        for (uint32_t j = 0; j < c; ++j) {
            unsigned a = s[j], b = (a == 6u);
            uint16_t v = b ? miss_x[im] : (uint16_t)((m >> (a * 10u)) & 0x3ffu); im += b;
            uint64_t lm = MTF10_LO[a];
            m = (m & ~((lm << 10) | 0x3ffULL)) | ((m & lm) << 10) | v;
            o[j] = v;
        }
    }
    uint32_t max_x = 0;
    for (unsigned y = 0; y < H; ++y) {
        uint32_t a = roff[y], c = rcnt[y];
        for (uint32_t j = 0; j < c; ++j) if (out_all[a + j] > max_x) max_x = out_all[a + j];
    }
    if (max_x >= W) *bad_flag = 1u;
}

static inline int decode_sy_rle_b64(const uint8_t **pp, const uint8_t *end, unsigned m, uint32_t *out_nsy, DecWS *ws) {
    const uint8_t *p = *pp;
    if (p >= end) return 0;
    unsigned cur = *p++ & 1u;
    uint32_t nr0 = 0, nr1 = 0, n_sy = 0;
    if (!get_vu(&p, end, &nr0) || !get_vu(&p, end, &nr1) || !get_vu(&p, end, &n_sy) || nr0 > m || nr1 > m || n_sy > m) return 0;
    if (nr0) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s2, nr0, &ws->P[0], ws->tmp_b8)) return 0; }
    if (nr1) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s3, nr1, &ws->P[0], ws->tmp_b8)) return 0; }
    *pp = p;
    *out_nsy = n_sy;
    memset(ws->b64_0, 0, ((m + 63u) >> 6) * 8u);
    unsigned pos = 0, i0 = 0, i1 = 0, cnt1 = 0;
    while (pos < m) {
        unsigned r;
        if (cur == 0u) {
            if (i0 >= nr0) return 0;
            r = ws->s2[i0++];
            if (r == 0u || pos + r > m) return 0;
            pos += r;
        } else {
            if (i1 >= nr1) return 0;
            r = ws->s3[i1++];
            if (r == 0u || pos + r > m) return 0;
            cnt1 += r;
            unsigned rem = r;
            while (rem) {
                unsigned wi = pos >> 6, bo = pos & 63u;
                unsigned take = 64u - bo; if (take > rem) take = rem;
                uint64_t mask = (take == 64u) ? ~0ULL : (((1ULL << take) - 1ULL) << bo);
                ws->b64_0[wi] |= mask;
                pos += take; rem -= take;
            }
        }
        cur ^= 1u;
    }
    return i0 == nr0 && i1 == nr1 && cnt1 == n_sy;
}

static inline void decode_mtf32_y(const uint16_t *syms, unsigned cnt, const uint16_t *miss_y, uint32_t n_my, uint32_t H, uint16_t *out, unsigned *bad_flag) {
    unsigned im = 0;
#if OES6_AVX512
    __m512i mv = _mm512_set1_epi16((short)0xffff);
    for (unsigned j = 0; j < cnt; ++j) {
        unsigned s = syms[j];
        unsigned is_miss = (s >= 32u);
        uint16_t cy = miss_y[im];
        im += is_miss;
        unsigned pidx = is_miss ? 31u : s;
        mv = _mm512_permutexvar_epi16(_mm512_load_si512(g_mtf32_perm[pidx]), mv);
        mv = _mm512_mask_mov_epi16(mv, (__mmask32)is_miss, _mm512_set1_epi16((short)cy));
        uint16_t v = (uint16_t)_mm512_cvtsi512_si32(mv);
        if (v >= H) *bad_flag = 1u;
        out[j] = v;
    }
#else
    uint16_t m[32];
    for (unsigned k = 0; k < 32u; ++k) m[k] = 0xffffu;
    for (unsigned j = 0; j < cnt; ++j) {
        unsigned s = syms[j];
        uint16_t v;
        if (s < 32u) {
            v = m[s];
            for (unsigned k = s; k > 0; --k) m[k] = m[k - 1u];
            m[0] = v;
        } else {
            v = miss_y[im++];
            for (unsigned k = 31u; k > 0; --k) m[k] = m[k - 1u];
            m[0] = v;
        }
        if (v >= H) *bad_flag = 1u;
        out[j] = v;
    }
#endif
    if (im != n_my) *bad_flag = 1u;
}

static inline void decode_mtf32_x_rows4(
    const uint16_t *syms_all, const int16_t *miss_dx,
    const uint32_t *roff, const uint32_t *rcnt, const uint32_t *rmiss_off,
    unsigned H, uint32_t W, uint16_t *out_all, unsigned *bad_flag) {
    unsigned act[2048], nact = 0;
    for (unsigned y = 0; y < H; ++y) if (rcnt[y]) act[nact++] = y;
    unsigned k = 0;
#if OES6_AVX512
    for (; k + 4u <= nact; k += 4u) {
        unsigned y0 = act[k], y1 = act[k+1], y2 = act[k+2], y3 = act[k+3];
        const uint16_t *s0 = syms_all + roff[y0], *s1 = syms_all + roff[y1], *s2 = syms_all + roff[y2], *s3 = syms_all + roff[y3];
        uint16_t *o0 = out_all + roff[y0], *o1 = out_all + roff[y1], *o2 = out_all + roff[y2], *o3 = out_all + roff[y3];
        uint32_t c0 = rcnt[y0], c1 = rcnt[y1], c2 = rcnt[y2], c3 = rcnt[y3];
        uint32_t im0 = rmiss_off[y0], im1 = rmiss_off[y1], im2 = rmiss_off[y2], im3 = rmiss_off[y3];
        uint32_t mn = c0 < c1 ? c0 : c1; if (c2 < mn) mn = c2; if (c3 < mn) mn = c3;
        __m512i mv0 = _mm512_set1_epi16((short)0xffff), mv1 = mv0, mv2 = mv0, mv3 = mv0;
        uint16_t px0 = 0, px1 = 0, px2 = 0, px3 = 0;
        for (uint32_t j = 0; j < mn; ++j) {
            unsigned a0 = s0[j], a1 = s1[j], a2 = s2[j], a3 = s3[j];
            unsigned m0 = (a0 >= 9u) & (a0 < 41u), m1 = (a1 >= 9u) & (a1 < 41u), m2 = (a2 >= 9u) & (a2 < 41u), m3 = (a3 >= 9u) & (a3 < 41u);
            unsigned b0 = (a0 == 41u), b1 = (a1 == 41u), b2 = (a2 == 41u), b3 = (a3 == 41u);
            uint16_t cx0 = (uint16_t)((int)px0 + (b0 ? (int)miss_dx[im0] : ((int)a0 - 4))); im0 += b0;
            uint16_t cx1 = (uint16_t)((int)px1 + (b1 ? (int)miss_dx[im1] : ((int)a1 - 4))); im1 += b1;
            uint16_t cx2 = (uint16_t)((int)px2 + (b2 ? (int)miss_dx[im2] : ((int)a2 - 4))); im2 += b2;
            uint16_t cx3 = (uint16_t)((int)px3 + (b3 ? (int)miss_dx[im3] : ((int)a3 - 4))); im3 += b3;
            mv0 = _mm512_permutexvar_epi16(_mm512_load_si512(g_mtf32_perm[m0 ? (a0 - 9u) : 31u]), mv0);
            mv1 = _mm512_permutexvar_epi16(_mm512_load_si512(g_mtf32_perm[m1 ? (a1 - 9u) : 31u]), mv1);
            mv2 = _mm512_permutexvar_epi16(_mm512_load_si512(g_mtf32_perm[m2 ? (a2 - 9u) : 31u]), mv2);
            mv3 = _mm512_permutexvar_epi16(_mm512_load_si512(g_mtf32_perm[m3 ? (a3 - 9u) : 31u]), mv3);
            mv0 = _mm512_mask_mov_epi16(mv0, (__mmask32)(m0 ^ 1u), _mm512_set1_epi16((short)cx0));
            mv1 = _mm512_mask_mov_epi16(mv1, (__mmask32)(m1 ^ 1u), _mm512_set1_epi16((short)cx1));
            mv2 = _mm512_mask_mov_epi16(mv2, (__mmask32)(m2 ^ 1u), _mm512_set1_epi16((short)cx2));
            mv3 = _mm512_mask_mov_epi16(mv3, (__mmask32)(m3 ^ 1u), _mm512_set1_epi16((short)cx3));
            px0 = m0 ? (uint16_t)_mm512_cvtsi512_si32(mv0) : cx0;
            px1 = m1 ? (uint16_t)_mm512_cvtsi512_si32(mv1) : cx1;
            px2 = m2 ? (uint16_t)_mm512_cvtsi512_si32(mv2) : cx2;
            px3 = m3 ? (uint16_t)_mm512_cvtsi512_si32(mv3) : cx3;
            o0[j] = px0; o1[j] = px1; o2[j] = px2; o3[j] = px3;
            if ((px0 >= W) | (px1 >= W) | (px2 >= W) | (px3 >= W)) *bad_flag = 1u;
        }
        const uint16_t *ss[4] = { s0, s1, s2, s3 };
        uint16_t *oo[4] = { o0, o1, o2, o3 };
        uint32_t cc[4] = { c0, c1, c2, c3 };
        uint32_t ii[4] = { im0, im1, im2, im3 };
        __m512i mmv[4] = { mv0, mv1, mv2, mv3 };
        uint16_t pxx[4] = { px0, px1, px2, px3 };
        for (int t = 0; t < 4; ++t) {
            __m512i mv = mmv[t]; uint16_t px = pxx[t]; uint32_t im = ii[t];
            for (uint32_t j = mn; j < cc[t]; ++j) {
                unsigned a = ss[t][j];
                unsigned m = (a >= 9u) & (a < 41u);
                unsigned b = (a == 41u);
                uint16_t cx = (uint16_t)((int)px + (b ? (int)miss_dx[im] : ((int)a - 4))); im += b;
                mv = _mm512_permutexvar_epi16(_mm512_load_si512(g_mtf32_perm[m ? (a - 9u) : 31u]), mv);
                mv = _mm512_mask_mov_epi16(mv, (__mmask32)(m ^ 1u), _mm512_set1_epi16((short)cx));
                px = m ? (uint16_t)_mm512_cvtsi512_si32(mv) : cx;
                oo[t][j] = px;
                if (px >= W) *bad_flag = 1u;
            }
        }
    }
#endif
    for (; k < nact; ++k) {
        unsigned y = act[k];
        const uint16_t *s = syms_all + roff[y];
        uint16_t *o = out_all + roff[y];
        uint32_t cnt = rcnt[y], im = rmiss_off[y];
        uint16_t m[32]; for (unsigned u = 0; u < 32u; ++u) m[u] = 0xffffu;
        uint16_t px = 0;
        for (uint32_t j = 0; j < cnt; ++j) {
            unsigned a = s[j];
            uint16_t v;
            if (a >= 9u && a < 41u) {
                unsigned idx = a - 9u;
                v = m[idx];
                for (unsigned u = idx; u > 0; --u) m[u] = m[u - 1u];
                m[0] = v;
            } else {
                int dx = (a == 41u) ? (int)miss_dx[im++] : ((int)a - 4);
                v = (uint16_t)((int)px + dx);
                for (unsigned u = 31u; u > 0; --u) m[u] = m[u - 1u];
                m[0] = v;
            }
            if (v >= W) *bad_flag = 1u;
            o[j] = v;
            px = v;
        }
    }
}

static const uint64_t MTF_LO[9] = {
    0ULL, 0xffULL, 0xffffULL, 0xffffffULL, 0xffffffffULL,
    0xffffffffffULL, 0xffffffffffffULL, 0xffffffffffffffULL, 0xffffffffffffffULL
};

static inline unsigned pow2_bits(unsigned v) {
    unsigned p = 0;
    while ((1u << p) < v) ++p;
    return p;
}

static inline void unzz16_array(uint16_t *a, unsigned n) {
    unsigned i = 0;
#if OES6_AVX512
    const __m512i one = _mm512_set1_epi16(1);
    const __m512i z0 = _mm512_setzero_si512();
    for (; i + 32u <= n; i += 32u) {
        __m512i v = _mm512_loadu_si512(a + i);
        __m512i r = _mm512_xor_si512(_mm512_srli_epi16(v, 1), _mm512_sub_epi16(z0, _mm512_and_si512(v, one)));
        _mm512_storeu_si512(a + i, r);
    }
#endif
    for (; i < n; ++i) a[i] = (uint16_t)unzz16(a[i]);
}

static int unpack_tile_pow2(const uint16_t *tid, const uint16_t *loc, unsigned n, unsigned sh, unsigned pw, uint32_t W, uint32_t H, uint16_t *xo, uint16_t *yo) {
    unsigned mask = (1u << sh) - 1u;
    unsigned xmask = (1u << pw) - 1u;
    unsigned i = 0;
#if OES6_AVX512
    const __m512i mv = _mm512_set1_epi16((short)mask);
    const __m512i xmv = _mm512_set1_epi16((short)xmask);
    const __m512i Wv = _mm512_set1_epi16((short)W);
    const __m512i Hv = _mm512_set1_epi16((short)H);
    const __m128i shv = _mm_cvtsi32_si128((int)sh);
    const __m128i pwv = _mm_cvtsi32_si128((int)pw);
    __mmask32 bad = 0;
    for (; i + 32u <= n; i += 32u) {
        __m512i tv = _mm512_loadu_si512(tid + i);
        __m512i lv = _mm512_loadu_si512(loc + i);
        __m512i tx = _mm512_and_si512(tv, xmv);
        __m512i ty = _mm512_srl_epi16(tv, pwv);
        __m512i xv = _mm512_or_si512(_mm512_sll_epi16(tx, shv), _mm512_and_si512(lv, mv));
        __m512i yv = _mm512_or_si512(_mm512_sll_epi16(ty, shv), _mm512_srl_epi16(lv, shv));
        bad |= _mm512_cmpge_epu16_mask(xv, Wv) | _mm512_cmpge_epu16_mask(yv, Hv);
        _mm512_storeu_si512(xo + i, xv);
        _mm512_storeu_si512(yo + i, yv);
    }
    if (bad) return 0;
#endif
    for (; i < n; ++i) {
        unsigned t = tid[i], l = loc[i];
        unsigned x = ((t & xmask) << sh) | (l & mask);
        unsigned y = ((t >> pw) << sh) | (l >> sh);
        if (x >= W || y >= H) return 0;
        xo[i] = (uint16_t)x; yo[i] = (uint16_t)y;
    }
    return 1;
}

static int apply_mtf8_decode(const uint16_t *tid, uint16_t *loc, unsigned n, unsigned nloc, size_t nt, uint64_t *mru) {
    unsigned bad = 0;
    for (unsigned i = 0; i < n; ++i) bad |= (tid[i] >= nt) | (loc[i] >= 8u + nloc);
    if (bad) return 0;
    memset(mru, 0xff, nt * 8u);
    unsigned lmask = nloc - 1u;
    for (unsigned i = 0; i < n; ++i) {
        unsigned id = tid[i], s = loc[i];
        uint64_t w = mru[id];
        unsigned hit = (s < 8u);
        unsigned l = hit ? (unsigned)((w >> (s << 3)) & lmask) : (s - 8u);
        uint64_t lm = MTF_LO[hit ? s : 8u];
        mru[id] = (w & ~((lm << 8) | 0xffULL)) | ((w & lm) << 8) | (uint64_t)l;
        loc[i] = (uint16_t)l;
    }
    return 1;
}

static _Thread_local DecWS *g_ws = NULL;

static DecWS *get_ws(uint32_t W, uint32_t H) {
    if (!g_ws) {
        g_ws = calloc(1, sizeof(DecWS));
        if (!g_ws) abort();
    }
    size_t ps1_sz = (size_t)(W + 2u) * (size_t)(H + 2u);
    size_t cell_sz = (size_t)W * (size_t)H;
    unsigned T8W = (W + 7u) / 8u, T8H = (H + 7u) / 8u; size_t N8 = (size_t)T8W * T8H;
    size_t row_words = (size_t)H * (size_t)((W + 63u) / 64u);
    size_t need_m8 = N8 > row_words ? N8 : row_words;
    unsigned S64W = (W + 63u) / 64u, S64H = (H + 63u) / 64u; size_t N64 = (size_t)S64W * S64H;

    if (ps1_sz > g_ws->ps1_cap) { free(g_ws->psurf1); g_ws->psurf1 = malloc(ps1_sz); g_ws->ps1_cap = ps1_sz; }
    if (ps1_sz > g_ws->ps32_cap) { free(g_ws->psurf32); g_ws->psurf32 = calloc(ps1_sz, 4u); g_ws->ps32_cap = ps1_sz; }
    size_t wf_need = row_words * 6u;
    if (wf_need > g_ws->wf_cap) { free(g_ws->wf_buf); g_ws->wf_buf = calloc(wf_need, 8u); g_ws->wf_cap = wf_need; }
    if (cell_sz > g_ws->cell_cap) { free(g_ws->cell_buf); g_ws->cell_buf = malloc(cell_sz); g_ws->cell_cap = cell_sz; }
    if (need_m8 > g_ws->m8_cap) {
        free(g_ws->m8_c); free(g_ws->m8_p);
        g_ws->m8_c = malloc(need_m8 * 8u); g_ws->m8_p = malloc(need_m8 * 8u); g_ws->m8_cap = need_m8;
    }
    if (N64 > g_ws->m64_cap) {
        free(g_ws->m64_c); free(g_ws->m64_p);
        g_ws->m64_c = malloc(N64 * 8u); g_ws->m64_p = malloc(N64 * 8u); g_ws->m64_cap = N64;
    }
    if (g_ws->lut_W != W || g_ws->lut_H != H) {
        for (int s = 1; s <= 3; ++s) {
            free(g_ws->lut_x[s]); free(g_ws->lut_y[s]);
            unsigned step = 1u << s;
            unsigned tw = (W + step - 1u) >> s, th = (H + step - 1u) >> s;
            size_t nt = (size_t)tw * th;
            if (nt <= 65536u) {
                g_ws->lut_x[s] = malloc(nt * 2u);
                g_ws->lut_y[s] = malloc(nt * 2u);
                for (unsigned ty = 0; ty < th; ++ty)
                    for (unsigned tx = 0; tx < tw; ++tx) {
                        g_ws->lut_x[s][(size_t)ty * tw + tx] = (uint16_t)(tx << s);
                        g_ws->lut_y[s][(size_t)ty * tw + tx] = (uint16_t)(ty << s);
                    }
            } else {
                g_ws->lut_x[s] = NULL; g_ws->lut_y[s] = NULL;
            }
        }
        free(g_ws->lut_b8); free(g_ws->lut_b16);
        g_ws->lut_b8 = malloc(H); g_ws->lut_b16 = malloc(H);
        for (unsigned y = 0; y < H; ++y) {
            unsigned b8 = (y * 8u) / H; if (b8 >= 8u) b8 = 7u;
            unsigned b16 = (y * 16u) / H; if (b16 >= 16u) b16 = 15u;
            g_ws->lut_b8[y] = (uint8_t)b8;
            g_ws->lut_b16[y] = (uint8_t)b16;
        }
        g_ws->lut_W = W; g_ws->lut_H = H;
    }
    return g_ws;
}

static inline void pack_ev16_u8p(const uint16_t *xs, const uint16_t *ys, const uint8_t *ps, const uint64_t *ts, unsigned m, Event *out) {
    unsigned i = 0;
#if OES6_AVX512
    const __m512i front = _mm512_setr_epi64(8, 0, 9, 1, 10, 2, 11, 3);
    const __m512i back  = _mm512_setr_epi64(12, 4, 13, 5, 14, 6, 15, 7);
    for (; i + 8u <= m; i += 8u) {
        __m128i xv = _mm_loadu_si128((const __m128i *)(xs + i));
        __m128i yv = _mm_loadu_si128((const __m128i *)(ys + i));
        __m128i pv = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(ps + i)));
        __m128i zv = _mm_setzero_si128();
        __m256i xy = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(xv, yv)), _mm_unpackhi_epi16(xv, yv), 1);
        __m256i pz = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(pv, zv)), _mm_unpackhi_epi16(pv, zv), 1);
        __m512i lo = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_unpacklo_epi32(xy, pz)), _mm256_unpackhi_epi32(xy, pz), 1);
        __m512i ord = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7), lo);
        __m512i tv = _mm512_loadu_si512(ts + i);
        _mm512_storeu_si512(out + i,     _mm512_permutex2var_epi64(tv, front, ord));
        _mm512_storeu_si512(out + i + 4, _mm512_permutex2var_epi64(tv, back, ord));
    }
#endif
    for (; i < m; ++i) out[i] = (Event){xs[i], ys[i], (int16_t)ps[i], 0, ts[i]};
}

static inline void prefix_sum_dt_fast(const uint16_t *dt_s, unsigned m, uint64_t t0, uint64_t *t_out) {
    uint64_t t = t0;
    t_out[0] = t;
    unsigned i = 1;
#if OES6_AVX512
    const __m512i idx1 = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
    const __m512i idx2 = _mm512_setr_epi64(0, 0, 0, 1, 2, 3, 4, 5);
    const __m512i idx4 = _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 2, 3);
    for (; i + 8u <= m; i += 8u) {
        __m128i d16 = _mm_loadu_si128((const __m128i *)(dt_s + i));
        __m512i d = _mm512_cvtepu16_epi64(d16);
        d = _mm512_add_epi64(d, _mm512_maskz_permutexvar_epi64(0xfe, idx1, d));
        d = _mm512_add_epi64(d, _mm512_maskz_permutexvar_epi64(0xfc, idx2, d));
        d = _mm512_add_epi64(d, _mm512_maskz_permutexvar_epi64(0xf0, idx4, d));
        __m512i tv = _mm512_add_epi64(_mm512_set1_epi64((long long)t), d);
        _mm512_storeu_si512(t_out + i, tv);
        t = t_out[i + 7u];
    }
#endif
    for (; i < m; ++i) { t += dt_s[i]; t_out[i] = t; }
}

static size_t encode_dt_section(uint8_t *out, const Event *tok, unsigned m, int level, uint8_t *chosen_mode) {
    uint16_t *sym = malloc((size_t)m * 2u);
    uint16_t *dsym = malloc((size_t)m * 2u);
    uint64_t *bigs = malloc((size_t)m * 8u);
    uint8_t *exbuf = malloc((size_t)m * 8u + 64u);
    uint8_t *cand = malloc((size_t)m * 10u + 32768u);
    uint8_t *best_b = malloc((size_t)m * 10u + 32768u);
    uint8_t *pl = malloc((size_t)m * 2u + 16384u);
    if (!sym || !dsym || !bigs || !exbuf || !cand || !best_b || !pl) abort();

    BitW bw; bw_init(&bw, exbuf);
    uint64_t prev_t = tok[0].t;
    unsigned zcnt = 0, nbig = 0;
    for (unsigned i = 0; i < m; ++i) {
        uint64_t dt = i ? tok[i].t - prev_t : 0;
        if (i && dt == 0) ++zcnt;
        if (dt >= 4094ULL) { dsym[i] = 4094u; bigs[nbig++] = dt; }
        else dsym[i] = (uint16_t)dt;
        uint64_t ev = 0; unsigned eb = 0;
        sym[i] = (uint16_t)dt_enc(dt, &ev, &eb);
        bw_put(&bw, ev, eb);
        prev_t = tok[i].t;
    }
    size_t exlen = bw_finish(&bw);

    uint8_t *big_enc = malloc((size_t)nbig * 10u + 16u);
    if (!big_enc) abort();
    size_t big_len = 0;
    for (unsigned i = 0; i < nbig; ++i) big_len += put_vu64(big_enc + big_len, bigs[i] - 4094ULL);

    size_t at = 0;
    at += put_vu(best_b + at, nbig);
    if (nbig) at += put_blob(best_b + at, big_enc, big_len);
    size_t pl_len = encode_plane_lv(pl, dsym, m, 1, level);
    at += put_blob(best_b + at, pl, pl_len);
    size_t best_len = at;
    *chosen_mode = DT_PLAIN;

    if (m >= 8192u) {
        const unsigned SB = 4096u;
        unsigned nsb = (m + SB - 1u) / SB;
        uint8_t sb_cls[68];
        double sb_mean[68];
        prev_t = tok[0].t;
        for (unsigned s = 0; s < nsb; ++s) {
            unsigned i0 = s * SB, i1 = i0 + SB < m ? i0 + SB : m;
            uint64_t sdt = 0;
            for (unsigned i = i0; i < i1; ++i) { sdt += i ? tok[i].t - prev_t : 0; prev_t = tok[i].t; }
            sb_mean[s] = (double)sdt / (double)(i1 - i0);
        }
        double mn = 1e300, mx = 0.0;
        for (unsigned s = 0; s < nsb; ++s) { double lm = log2(sb_mean[s] + 0.05); if (lm < mn) mn = lm; if (lm > mx) mx = lm; }
        if (mx - mn > 0.5) {
            unsigned K = mx - mn > 1.6 ? 4u : 2u;
            uint16_t *sub_s = malloc((size_t)m * 2u);
            unsigned cnt[4] = {0}, off[4] = {0};
            for (unsigned s = 0; s < nsb; ++s) {
                double lm = log2(sb_mean[s] + 0.05);
                unsigned c = (unsigned)((lm - mn) / (mx - mn + 1e-9) * (double)K);
                if (c >= K) c = K - 1u;
                sb_cls[s] = (uint8_t)c;
                unsigned i0 = s * SB, i1 = i0 + SB < m ? i0 + SB : m;
                cnt[c] += i1 - i0;
            }
            unsigned acc = 0;
            for (unsigned c = 0; c < K; ++c) { off[c] = acc; acc += cnt[c]; }
            unsigned cur[4]; memcpy(cur, off, sizeof(cur));
            for (unsigned s = 0; s < nsb; ++s) {
                unsigned c = sb_cls[s];
                unsigned i0 = s * SB, i1 = i0 + SB < m ? i0 + SB : m;
                memcpy(sub_s + cur[c], dsym + i0, (size_t)(i1 - i0) * 2u);
                cur[c] += i1 - i0;
            }
            size_t cat = 0;
            cand[cat++] = (uint8_t)K;
            cand[cat++] = (uint8_t)nsb;
            memcpy(cand + cat, sb_cls, nsb); cat += nsb;
            cat += put_vu(cand + cat, nbig);
            if (nbig) cat += put_blob(cand + cat, big_enc, big_len);
            for (unsigned c = 0; c < K; ++c) {
                cat += put_vu(cand + cat, cnt[c]);
                if (cnt[c]) { size_t cl = encode_plane_lv(pl, sub_s + off[c], cnt[c], 1, level); cat += put_blob(cand + cat, pl, cl); }
            }
            size_t smargin = (level >= 1) ? 0u : (size_t)(m / 256u);
            if (cat + smargin < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = DT_SUB; }
            free(sub_s);
        }
    }
    free(big_enc); free(dsym); free(bigs);

    if (m >= 128u && zcnt * 3u >= m * 2u) {
        uint16_t *zr_s = malloc((size_t)m * 2u), *nz_s = malloc((size_t)m * 2u);
        uint32_t *big_z = malloc((size_t)m * 4u);
        uint64_t *big_d = malloc((size_t)m * 8u);
        unsigned n_nz = 0, run = 0, nbz = 0, nbd = 0;
        prev_t = tok[0].t;
        for (unsigned i = 1; i < m; ++i) {
            uint64_t dt = tok[i].t - prev_t;
            prev_t = tok[i].t;
            if (dt == 0) ++run;
            else {
                if (run >= 4094u) { zr_s[n_nz] = 4094u; big_z[nbz++] = run; }
                else zr_s[n_nz] = (uint16_t)run;
                uint64_t dm1 = dt - 1ULL;
                if (dm1 >= 4094ULL) { nz_s[n_nz] = 4094u; big_d[nbd++] = dm1; }
                else nz_s[n_nz] = (uint16_t)dm1;
                ++n_nz; run = 0;
            }
        }
        size_t cat = 0;
        cat += put_vu(cand + cat, n_nz);
        cat += put_vu(cand + cat, run);
        cat += put_vu(cand + cat, nbz);
        if (nbz) { memcpy(cand + cat, big_z, (size_t)nbz * 4u); cat += (size_t)nbz * 4u; }
        cat += put_vu(cand + cat, nbd);
        if (nbd) { memcpy(cand + cat, big_d, (size_t)nbd * 8u); cat += (size_t)nbd * 8u; }
        size_t l1 = encode_plane_lv(pl, zr_s, n_nz, 1, level); cat += put_blob(cand + cat, pl, l1);
        size_t l2 = encode_plane_lv(pl, nz_s, n_nz, 1, level); cat += put_blob(cand + cat, pl, l2);
        if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = DT_ZRUN; }
        free(zr_s); free(nz_s); free(big_z); free(big_d);
    }

    if (level >= 99 && m >= 2048u) {
        const unsigned SB = 4096u;
        unsigned nsb = (m + SB - 1u) / SB;
        uint8_t sb_cls[68];
        double sb_mean[68];
        prev_t = tok[0].t;
        for (unsigned s = 0; s < nsb; ++s) {
            unsigned i0 = s * SB, i1 = i0 + SB < m ? i0 + SB : m;
            uint64_t sdt = 0;
            for (unsigned i = i0; i < i1; ++i) { sdt += i ? tok[i].t - prev_t : 0; prev_t = tok[i].t; }
            sb_mean[s] = (double)sdt / (double)(i1 - i0);
        }
        double mn = 1e300, mx = 0.0;
        for (unsigned s = 0; s < nsb; ++s) { double lm = log2(sb_mean[s] + 0.05); if (lm < mn) mn = lm; if (lm > mx) mx = lm; }
        unsigned K = mx > mn + 0.6 ? 4u : 2u;
        for (unsigned s = 0; s < nsb; ++s) {
            double lm = log2(sb_mean[s] + 0.05);
            unsigned c = mx > mn + 0.25 ? (unsigned)((lm - mn) / (mx - mn + 1e-9) * (double)K) : 0u;
            if (c >= K) c = K - 1u;
            sb_cls[s] = (uint8_t)c;
        }
        unsigned nctx = K * 2u;
        unsigned cnt[8] = {0}, off[8] = {0};
        unsigned pz = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned c = sb_cls[i >> 12] * 2u + pz;
            ++cnt[c];
            pz = (sym[i] == 0);
        }
        unsigned acc = 0;
        for (unsigned c = 0; c < nctx; ++c) { off[c] = acc; acc += cnt[c]; }
        uint16_t *sub = malloc((size_t)m * 2u);
        unsigned cur[8]; memcpy(cur, off, sizeof(cur));
        pz = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned c = sb_cls[i >> 12] * 2u + pz;
            sub[cur[c]++] = sym[i];
            pz = (sym[i] == 0);
        }
        size_t cat = 0;
        cand[cat++] = (uint8_t)K;
        cand[cat++] = (uint8_t)nsb;
        memcpy(cand + cat, sb_cls, nsb); cat += nsb;
        for (unsigned c = 0; c < nctx; ++c) {
            cat += put_vu(cand + cat, cnt[c]);
            if (cnt[c]) { size_t cl = encode_plane(pl, sub + off[c], cnt[c], 0); cat += put_blob(cand + cat, pl, cl); }
        }
        cat += put_blob(cand + cat, exbuf, exlen);
        if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = DT_CTX_SIMD; }
        free(sub);
    }


    if (m >= 256u) {
        const unsigned MB = 256u;
        unsigned nmb = (m + MB - 1u) / MB;
        uint16_t *fsym = malloc((size_t)m * 2u);
        uint8_t *fex = malloc((size_t)m * 8u + 64u);
        BitW fbw; bw_init(&fbw, fex);
        uint32_t mb_sum[1028];
        prev_t = tok[0].t;
        for (unsigned b = 0; b < nmb; ++b) {
            unsigned i0 = b * MB, i1 = i0 + MB < m ? i0 + MB : m;
            uint32_t sl = 0;
            for (unsigned i = i0; i < i1; ++i) {
                uint64_t dt = i ? tok[i].t - prev_t : 0;
                prev_t = tok[i].t;
                uint64_t ev = 0; unsigned eb = 0;
                fsym[i] = (uint16_t)dt_fine_enc(dt, &ev, &eb);
                bw_put64(&fbw, ev, eb);
                sl += dt ? (ilog2_u64(dt) + 1u) : 0u;
            }
            mb_sum[b] = (sl * 256u) / (i1 - i0);
        }
        size_t fexlen = bw_finish(&fbw);
        {
            size_t cat = 0;
            cand[cat++] = 1u;
            cat += put_vu(cand + cat, nmb);
            size_t l = encode_plane_lv(pl, fsym, m, 0, level);
            cat += put_blob(cand + cat, pl, l);
            cat += put_blob(cand + cat, fex, fexlen);
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = DT_MB; }
        }
        if (nmb >= 8u) {
            uint32_t sorted[1028];
            memcpy(sorted, mb_sum, nmb * 4u);
            for (unsigned i = 1u; i < nmb; ++i) {
                uint32_t key = sorted[i];
                unsigned j = i;
                while (j > 0 && sorted[j - 1u] > key) { sorted[j] = sorted[j - 1u]; --j; }
                sorted[j] = key;
            }
            uint32_t q1 = sorted[nmb / 4u], q2 = sorted[nmb / 2u], q3 = sorted[(nmb * 3u) / 4u];
            if (q3 > q1 + 64u) {
                uint8_t cls[1028];
                unsigned cnt[4] = {0}, off[4] = {0}, cur[4] = {0};
                for (unsigned b = 0; b < nmb; ++b) {
                    unsigned c0 = (mb_sum[b] > q1) + (mb_sum[b] > q2) + (mb_sum[b] > q3);
                    cls[b] = (uint8_t)c0;
                    unsigned i0 = b * MB, i1 = i0 + MB < m ? i0 + MB : m;
                    cnt[c0] += (i1 - i0);
                }
                unsigned acc = 0;
                for (unsigned k = 0; k < 4u; ++k) { off[k] = acc; cur[k] = acc; acc += cnt[k]; }
                uint16_t *sub = malloc((size_t)m * 2u);
                for (unsigned b = 0; b < nmb; ++b) {
                    unsigned c0 = cls[b], i0 = b * MB, i1 = i0 + MB < m ? i0 + MB : m;
                    memcpy(sub + cur[c0], fsym + i0, (size_t)(i1 - i0) * 2u);
                    cur[c0] += (i1 - i0);
                }
                size_t cat = 0;
                cand[cat++] = 4u;
                cat += put_vu(cand + cat, nmb);
                for (unsigned b = 0; b < nmb; b += 4u) {
                    uint8_t pk = 0;
                    for (unsigned j = 0; j < 4u && b + j < nmb; ++j) pk |= (uint8_t)(cls[b + j] << (j * 2u));
                    cand[cat++] = pk;
                }
                for (unsigned k = 0; k < 4u; ++k) {
                    cat += put_vu(cand + cat, cnt[k]);
                    if (cnt[k]) {
                        size_t l = encode_plane_lv(pl, sub + off[k], cnt[k], 0, level);
                        cat += put_blob(cand + cat, pl, l);
                    }
                }
                cat += put_blob(cand + cat, fex, fexlen);
                size_t mb_pen = (level == 0 && *chosen_mode == DT_PLAIN) ? (size_t)(m / 96u) : 0u;
                if (cat + mb_pen < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = DT_MB; }
                free(sub);
            }
        }
        if (level >= 1) {
            uint8_t *dctx = malloc(m);
            uint32_t ewma = 16u;
            unsigned pd = 0u;
            prev_t = tok[0].t;
            for (unsigned i = 0; i < m; ++i) {
                uint64_t dt = i ? tok[i].t - prev_t : 0;
                prev_t = tok[i].t;
                unsigned eb = (ewma < 4u) ? 0u : (ewma < 32u ? 1u : 2u);
                dctx[i] = (uint8_t)(eb * 2u + pd);
                uint32_t dtc = dt > 65535ULL ? 65535u : (uint32_t)dt;
                ewma = (ewma * 15u + dtc) >> 4;
                pd = (dt != 0ULL) ? 1u : 0u;
            }
            size_t cat = 0;
            cand[cat++] = 1u;
            cat += encode_ctx_planes(cand + cat, fsym, dctx, m, 6u, 0, level, pl);
            cat += put_blob(cand + cat, fex, fexlen);
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = DT_EWMA; }
            free(dctx);
        }
        free(fsym); free(fex);
    }
    if (level >= 1 && m >= 256u) {
        uint16_t *zr_s = malloc((size_t)m * 2u), *nz_s = malloc((size_t)m * 2u);
        uint8_t *zr_c = malloc(m);
        uint8_t *zex = malloc((size_t)m * 12u + 64u);
        BitW zbw; bw_init(&zbw, zex);
        unsigned n_nz = 0, run = 0, prev_zr = 0;
        prev_t = tok[0].t;
        for (unsigned i = 1u; i < m; ++i) {
            uint64_t dt = tok[i].t - prev_t;
            prev_t = tok[i].t;
            if (dt == 0ULL) { ++run; }
            else {
                uint64_t evz = 0, evd = 0; unsigned ebz = 0, ebd = 0;
                zr_s[n_nz] = (uint16_t)dt_fine_enc(run, &evz, &ebz);
                nz_s[n_nz] = (uint16_t)dt_fine_enc(dt - 1ULL, &evd, &ebd);
                bw_put64(&zbw, evz, ebz);
                bw_put64(&zbw, evd, ebd);
                zr_c[n_nz] = (uint8_t)(prev_zr == 0u ? 0u : (prev_zr <= 2u ? 1u : (prev_zr <= 8u ? 2u : 3u)));
                prev_zr = run; run = 0u; ++n_nz;
            }
        }
        size_t zexlen = bw_finish(&zbw);
        if (n_nz > 0u) {
            size_t cat = 0;
            cand[cat++] = 0u;
            cat += put_vu(cand + cat, n_nz);
            cat += put_vu(cand + cat, run);
            cat += encode_ctx_planes(cand + cat, zr_s, zr_c, n_nz, 4u, 0, level, pl);
            size_t ln = encode_plane_lv(pl, nz_s, n_nz, 0, level);
            cat += put_blob(cand + cat, pl, ln);
            cat += put_blob(cand + cat, zex, zexlen);
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = DT_EWMA; }
        }
        free(zr_s); free(nz_s); free(zr_c); free(zex);
    }
    if (zcnt * 2u >= m && m >= 1024u) {
        uint16_t *zr_s = malloc((size_t)m * 2u), *nz_s = malloc((size_t)m * 2u);
        uint32_t *big_z = malloc((size_t)m * 4u);
        uint64_t *big_d = malloc((size_t)m * 8u);
        unsigned n_nz = 0, run = 0, nbz = 0, nbd = 0;
        prev_t = tok[0].t;
        for (unsigned i = 1u; i < m; ++i) {
            uint64_t dt = tok[i].t - prev_t;
            prev_t = tok[i].t;
            if (dt == 0) { ++run; }
            else {
                if (run >= 4094u) { zr_s[n_nz] = 4094u; big_z[nbz++] = run; } else zr_s[n_nz] = (uint16_t)run;
                uint64_t dm1 = dt - 1ULL;
                if (dm1 >= 4094ULL) { nz_s[n_nz] = 4094u; big_d[nbd++] = dm1; } else nz_s[n_nz] = (uint16_t)dm1;
                ++n_nz; run = 0;
            }
        }
        if (n_nz >= 512u) {
            size_t cat = 0;
            cand[cat++] = 2u;
            cat += put_vu(cand + cat, n_nz);
            cat += put_vu(cand + cat, run);
            cat += put_vu(cand + cat, nbz);
            if (nbz) { memcpy(cand + cat, big_z, (size_t)nbz * 4u); cat += (size_t)nbz * 4u; }
            cat += put_vu(cand + cat, nbd);
            if (nbd) { memcpy(cand + cat, big_d, (size_t)nbd * 8u); cat += (size_t)nbd * 8u; }
            unsigned sbl = (n_nz + 3u) / 4u;
            for (unsigned b = 0; b < 4u; ++b) {
                unsigned i0 = b * sbl, i1 = i0 + sbl < n_nz ? i0 + sbl : n_nz;
                size_t l1 = encode_plane_lv(pl, zr_s + i0, i1 - i0, 1, level); cat += put_blob(cand + cat, pl, l1);
                size_t l2 = encode_plane_lv(pl, nz_s + i0, i1 - i0, 1, level); cat += put_blob(cand + cat, pl, l2);
            }
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = DT_MB; }
        }
        free(zr_s); free(nz_s); free(big_z); free(big_d);
    }

    memcpy(out, best_b, best_len);
    free(sym); free(exbuf); free(cand); free(best_b); free(pl);
    return best_len;
}

static int finish_dt_plain(const uint8_t *bigs, size_t big_l, uint32_t nbig, uint64_t t0, unsigned m, uint64_t *t_out, DecWS *ws) {
    ws->dt_s[0] = 0;
    if (nbig == 0u) { prefix_sum_dt_fast(ws->dt_s, m, t0, t_out); return 1; }
    uint64_t t = t0; t_out[0] = t;
    const uint8_t *bp = bigs, *be = bigs + big_l;
    unsigned bi = 0;
    for (unsigned i = 1; i < m; ++i) {
        unsigned d = ws->dt_s[i];
        if (__builtin_expect(d == 4094u, 0)) {
            uint64_t ex = 0;
            if (bi >= nbig || !get_vu64(&bp, be, &ex)) return 0;
            t += 4094ULL + ex;
            ++bi;
        } else t += d;
        t_out[i] = t;
    }
    return bi == nbig && bp == be;
}

static int decode_dt_section(const uint8_t *in, size_t len, uint8_t mode, uint64_t t0, unsigned m, uint64_t *t_out, DecWS *ws) {
    const uint8_t *p = in, *end = in + len;
    if (mode == DT_PLAIN) {
        uint32_t nbig = 0;
        if (!get_vu(&p, end, &nbig) || nbig > m) return 0;
        const uint8_t *bigs = NULL; size_t big_l = 0;
        if (nbig && !get_blob(&p, end, &bigs, &big_l)) return 0;
        const uint8_t *pl; size_t pl_l;
        if (!get_blob(&p, end, &pl, &pl_l) || p != end) return 0;
        if (!decode_plane(pl, pl_l, ws->dt_s, m, &ws->P[0], ws->tmp_b8)) return 0;
        return finish_dt_plain(bigs, big_l, nbig, t0, m, t_out, ws);
    }
    if (mode == DT_SUB) {
        if (len < 2u) return 0;
        unsigned K = *p++, nsb = *p++;
        if (K < 1u || K > 4u || nsb > 64u || (size_t)(end - p) < nsb) return 0;
        const uint8_t *sb_cls = p; p += nsb;
        uint32_t nbig = 0;
        if (!get_vu(&p, end, &nbig) || nbig > m) return 0;
        const uint8_t *bigs = NULL; size_t big_l = 0;
        if (nbig && !get_blob(&p, end, &bigs, &big_l)) return 0;
        unsigned cnt[4] = {0}, off[4] = {0}, acc = 0;
        int rc[4] = {0};
        for (unsigned c = 0; c < K; ++c) {
            if (!get_vu(&p, end, &cnt[c]) || cnt[c] > m - acc) return 0;
            off[c] = acc;
            if (cnt[c]) {
                const uint8_t *pl; size_t pl_l;
                if (!get_blob(&p, end, &pl, &pl_l)) return 0;
                rc[c] = plane_begin(pl, pl_l, ws->s1 + acc, cnt[c], &ws->P[c], ws->tmp_b8);
                if (!rc[c]) return 0;
                if (rc[c] == 2) ans_init_state(&ws->P[c]);
            }
            acc += cnt[c];
        }
        if (acc != m || p != end) return 0;
        for (;;) {
            PlaneDec *Q[4]; unsigned nq = 0, mn = UINT_MAX;
            for (unsigned c = 0; c < K; ++c) {
                if (rc[c] == 2 && cnt[c] >= ws->P[c].done + 16u) {
                    Q[nq++] = &ws->P[c];
                    unsigned rem = cnt[c] - ws->P[c].done;
                    if (rem < mn) mn = rem;
                }
            }
            if (nq == 0) break;
            if (!ans_step_multi(Q, nq, mn)) return 0;
        }
        for (unsigned c = 0; c < K; ++c)
            if (rc[c] == 2 && !ans_finish_one(&ws->P[c], cnt[c])) return 0;
        const unsigned SB = 4096u;
        unsigned cur[4]; memcpy(cur, off, sizeof(cur));
        for (unsigned s = 0; s < nsb; ++s) {
            unsigned c = sb_cls[s]; if (c >= K) return 0;
            unsigned i0 = s * SB, i1 = i0 + SB < m ? i0 + SB : m;
            if (cur[c] + (i1 - i0) > off[c] + cnt[c]) return 0;
            memcpy(ws->dt_s + i0, ws->s1 + cur[c], (size_t)(i1 - i0) * 2u);
            cur[c] += i1 - i0;
        }
        return finish_dt_plain(bigs, big_l, nbig, t0, m, t_out, ws);
    }
    if (mode == DT_ZRUN) {
        uint32_t n_nz, tail_run, nbz, nbd;
        if (!get_vu(&p, end, &n_nz) || !get_vu(&p, end, &tail_run) || n_nz > m) return 0;
        if (!get_vu(&p, end, &nbz) || nbz > n_nz || (size_t)(end - p) < (size_t)nbz * 4u) return 0;
        const uint8_t *big_z = p; p += (size_t)nbz * 4u;
        if (!get_vu(&p, end, &nbd) || nbd > n_nz || (size_t)(end - p) < (size_t)nbd * 8u) return 0;
        const uint8_t *big_d = p; p += (size_t)nbd * 8u;
        const uint8_t *p1, *p2; size_t l1, l2;
        if (!get_blob(&p, end, &p1, &l1) || !get_blob(&p, end, &p2, &l2) || p != end) return 0;
        PlaneDec *Q[2]; unsigned nq = 0;
        int r1 = plane_begin(p1, l1, ws->s1, n_nz, &ws->P[0], ws->tmp_b8);
        int r2 = plane_begin(p2, l2, ws->s2, n_nz, &ws->P[1], ws->tmp_b8);
        if (!r1 || !r2) return 0;
        if (r1 == 2) Q[nq++] = &ws->P[0];
        if (r2 == 2) Q[nq++] = &ws->P[1];
        if (!ans_run_multi(Q, nq, n_nz)) return 0;
        uint64_t t = t0;
        unsigned pos = 0;
        t_out[pos++] = t;
        if (nbz == 0u && nbd == 0u) {
            for (unsigned k = 0; k < n_nz; ++k) {
                unsigned zr = ws->s1[k];
                uint64_t dt = (uint64_t)ws->s2[k] + 1ULL;
                if (zr > m - pos) return 0;
                if (zr) {
#if OES6_AVX512
                    __m512i tv = _mm512_set1_epi64((long long)t);
                    unsigned endp = pos + zr;
                    _mm512_storeu_si512(t_out + pos, tv);
                    if (zr > 8u) {
                        unsigned p2i = pos + 8u;
                        for (; p2i + 8u <= endp; p2i += 8u) _mm512_storeu_si512(t_out + p2i, tv);
                        if (p2i < endp) _mm512_storeu_si512(t_out + p2i, tv);
                    }
                    pos = endp;
#else
                    for (unsigned z = 0; z < zr; ++z) t_out[pos++] = t;
#endif
                }
                if (pos >= m) return 0;
                t += dt;
                t_out[pos++] = t;
            }
        } else {
            unsigned iz = 0, id = 0;
            for (unsigned k = 0; k < n_nz; ++k) {
                unsigned zr = ws->s1[k];
                if (zr == 4094u) { if (iz >= nbz) return 0; zr = rd32(big_z + (size_t)iz * 4u); ++iz; }
                uint64_t dt = (uint64_t)ws->s2[k];
                if (dt == 4094ULL) { if (id >= nbd) return 0; dt = rd64(big_d + (size_t)id * 8u); ++id; }
                ++dt;
                if (zr > m - pos) return 0;
                for (unsigned z = 0; z < zr; ++z) t_out[pos++] = t;
                if (pos >= m) return 0;
                t += dt;
                t_out[pos++] = t;
            }
            if (iz != nbz || id != nbd) return 0;
        }
        if (pos + tail_run != m) return 0;
        for (unsigned z = 0; z < tail_run; ++z) t_out[pos++] = t;
        return 1;
    }
    if (mode == DT_EWMA) {
        if (p >= end) return 0;
        unsigned sub = *p++;
        if (sub == 0u) {
            uint32_t n_nz = 0, tail = 0;
            if (!get_vu(&p, end, &n_nz) || !get_vu(&p, end, &tail) || n_nz >= m || tail >= m) return 0;
            uint32_t cnt[4], off[4], pos[4];
            if (!decode_ctx_planes(&p, end, n_nz, 4u, ws->s1, cnt, off, ws)) return 0;
            const uint8_t *pnz, *exb; size_t lnz, ex_l;
            if (!get_blob(&p, end, &pnz, &lnz) || !decode_plane(pnz, lnz, ws->s2, n_nz, &ws->P[0], ws->tmp_b8)) return 0;
            if (!get_blob(&p, end, &exb, &ex_l) || p != end) return 0;
            BitR br; br_init(&br, exb, ex_l);
            memcpy(pos, off, sizeof(pos));
            uint64_t cur = t0;
            unsigned out_i = 0, prev_zr = 0;
            t_out[out_i++] = cur;
            for (unsigned i = 0; i < n_nz; ++i) {
                unsigned c0 = prev_zr == 0u ? 0u : (prev_zr <= 2u ? 1u : (prev_zr <= 8u ? 2u : 3u));
                if (pos[c0] >= off[c0] + cnt[c0]) return 0;
                uint64_t r64 = dt_fine_dec(ws->s1[pos[c0]++], &br);
                uint64_t dm1 = dt_fine_dec(ws->s2[i], &br);
                if (r64 > (uint64_t)(m - out_i - 1u)) return 0;
                unsigned r = (unsigned)r64;
                for (unsigned k = 0; k < r; ++k) t_out[out_i++] = cur;
                cur += dm1 + 1ULL;
                t_out[out_i++] = cur;
                prev_zr = r;
            }
            for (unsigned c0 = 0; c0 < 4u; ++c0) if (pos[c0] != off[c0] + cnt[c0]) return 0;
            if (out_i + tail != m) return 0;
            for (unsigned k = 0; k < tail; ++k) t_out[out_i++] = cur;
            return 1;
        }
        if (sub == 1u) {
            uint32_t cnt[6], off[6], pos[6];
            if (!decode_ctx_planes(&p, end, m, 6u, ws->dt_s, cnt, off, ws)) return 0;
            const uint8_t *exb; size_t ex_l;
            if (!get_blob(&p, end, &exb, &ex_l) || p != end) return 0;
            BitR br; br_init(&br, exb, ex_l);
            memcpy(pos, off, sizeof(pos));
            uint32_t ewma = 16u;
            unsigned pd = 0u;
            uint64_t cur = t0;
            for (unsigned i = 0; i < m; ++i) {
                unsigned eb = (ewma < 4u) ? 0u : (ewma < 32u ? 1u : 2u);
                unsigned c0 = eb * 2u + pd;
                if (pos[c0] >= off[c0] + cnt[c0]) return 0;
                uint64_t d = dt_fine_dec(ws->dt_s[pos[c0]++], &br);
                if (i) cur += d;
                t_out[i] = cur;
                uint32_t dtc = d > 65535ULL ? 65535u : (uint32_t)d;
                ewma = (ewma * 15u + dtc) >> 4;
                pd = (d != 0ULL) ? 1u : 0u;
            }
            for (unsigned c0 = 0; c0 < 6u; ++c0) if (pos[c0] != off[c0] + cnt[c0]) return 0;
            return 1;
        }
        return 0;
    }
    if (mode == DT_MB) {
        if (p >= end) return 0;
        unsigned K = *p++;
        if (K == 2u) {
            uint32_t n_nz = 0, tail = 0, nbz = 0, nbd = 0;
            if (!get_vu(&p, end, &n_nz) || !get_vu(&p, end, &tail) || n_nz > m || tail > m) return 0;
            if (!get_vu(&p, end, &nbz) || nbz > n_nz || (size_t)(end - p) < (size_t)nbz * 4u) return 0;
            const uint8_t *bzp = p; p += (size_t)nbz * 4u;
            if (!get_vu(&p, end, &nbd) || nbd > n_nz || (size_t)(end - p) < (size_t)nbd * 8u) return 0;
            const uint8_t *bdp = p; p += (size_t)nbd * 8u;
            unsigned sbl = (n_nz + 3u) / 4u;
            for (unsigned b = 0; b < 4u; ++b) {
                unsigned i0 = b * sbl, i1 = i0 + sbl < n_nz ? i0 + sbl : n_nz, cnt = i1 - i0;
                const uint8_t *p1, *p2; size_t l1, l2;
                if (!get_blob(&p, end, &p1, &l1) || !get_blob(&p, end, &p2, &l2)) return 0;
                int r1 = plane_begin(p1, l1, ws->s1 + i0, cnt, &ws->P[0], ws->tmp_b8);
                int r2 = plane_begin(p2, l2, ws->s2 + i0, cnt, &ws->P[1], ws->tmp_b8);
                if (!r1 || !r2) return 0;
                PlaneDec *Q[2]; unsigned nq = 0;
                if (r1 == 2) { ans_init_state(&ws->P[0]); Q[nq++] = &ws->P[0]; }
                if (r2 == 2) { ans_init_state(&ws->P[1]); Q[nq++] = &ws->P[1]; }
                if (nq && !ans_step_multi(Q, nq, cnt)) return 0;
                if (r1 == 2 && !ans_finish_one(&ws->P[0], cnt)) return 0;
                if (r2 == 2 && !ans_finish_one(&ws->P[1], cnt)) return 0;
            }
            if (p != end) return 0;
            uint64_t cur = t0;
            unsigned pos = 0, ibz = 0, ibd = 0;
            t_out[pos++] = cur;
            for (unsigned i = 0; i < n_nz; ++i) {
                unsigned r = ws->s1[i];
                if (r == 4094u) { if (ibz >= nbz) return 0; r = rd32(bzp + (size_t)ibz * 4u); ++ibz; }
                if (pos + r >= m) return 0;
                for (unsigned k = 0; k < r; ++k) t_out[pos++] = cur;
                uint64_t dm1 = ws->s2[i];
                if (dm1 == 4094ULL) { if (ibd >= nbd) return 0; dm1 = rd64(bdp + (size_t)ibd * 8u); ++ibd; }
                cur += dm1 + 1ULL;
                t_out[pos++] = cur;
            }
            if (pos + tail != m || ibz != nbz || ibd != nbd) return 0;
            for (unsigned k = 0; k < tail; ++k) t_out[pos++] = cur;
            return 1;
        }
        uint32_t nmb = 0;
        if (!get_vu(&p, end, &nmb) || nmb != (m + 255u) / 256u || (K != 1u && K != 4u)) return 0;
        if (K == 1u) {
            const uint8_t *pl, *exb; size_t pl_l, ex_l;
            if (!get_blob(&p, end, &pl, &pl_l) || !get_blob(&p, end, &exb, &ex_l) || p != end) return 0;
            if (!decode_plane(pl, pl_l, ws->dt_s, m, &ws->P[0], ws->tmp_b8)) return 0;
            BitR br; br_init(&br, exb, ex_l);
            uint64_t cur = t0;
            for (unsigned i = 0; i < m; ++i) {
                uint64_t d = dt_fine_dec(ws->dt_s[i], &br);
                if (i) cur += d;
                t_out[i] = cur;
            }
            return 1;
        }
        unsigned pkb = (nmb + 3u) >> 2;
        if ((size_t)(end - p) < pkb) return 0;
        uint8_t cls[1028];
        for (unsigned b = 0; b < nmb; ++b) cls[b] = (uint8_t)((p[b >> 2] >> ((b & 3u) * 2u)) & 3u);
        p += pkb;
        unsigned cnt[4] = {0}, off[4] = {0}, acc = 0;
        for (unsigned k = 0; k < 4u; ++k) {
            uint32_t ck = 0;
            if (!get_vu(&p, end, &ck) || ck > m - acc) return 0;
            cnt[k] = ck; off[k] = acc; acc += ck;
            if (ck) {
                const uint8_t *pl; size_t pl_l;
                if (!get_blob(&p, end, &pl, &pl_l) || !decode_plane(pl, pl_l, ws->dt_s + off[k], ck, &ws->P[0], ws->tmp_b8)) return 0;
            }
        }
        const uint8_t *exb; size_t ex_l;
        if (acc != m || !get_blob(&p, end, &exb, &ex_l) || p != end) return 0;
        BitR br; br_init(&br, exb, ex_l);
        unsigned cur_p[4]; memcpy(cur_p, off, sizeof(cur_p));
        uint64_t cur = t0;
        for (unsigned b = 0; b < nmb; ++b) {
            unsigned c0 = cls[b], i0 = b * 256u, i1 = i0 + 256u < m ? i0 + 256u : m;
            unsigned len_mb = i1 - i0;
            if (cur_p[c0] + len_mb > off[c0] + cnt[c0]) return 0;
            const uint16_t *sp = ws->dt_s + cur_p[c0];
            cur_p[c0] += len_mb;
            for (unsigned j = 0; j < len_mb; ++j) {
                uint64_t d = dt_fine_dec(sp[j], &br);
                if (i0 + j) cur += d;
                t_out[i0 + j] = cur;
            }
        }
        return 1;
    }

    if (mode == DT_CTX_SIMD) {
        if (len < 2u) return 0;
        unsigned K = *p++, nsb = *p++;
        if (K < 1u || K > 4u || nsb > 64u || (size_t)(end - p) < nsb) return 0;
        const uint8_t *sb_cls = p; p += nsb;
        unsigned nctx = K * 2u;
        unsigned cnt[8] = {0}, off[8] = {0}, acc = 0;
        for (unsigned c = 0; c < nctx; ++c) {
            if (!get_vu(&p, end, &cnt[c]) || cnt[c] > m - acc) return 0;
            off[c] = acc;
            if (cnt[c]) {
                const uint8_t *pl; size_t pl_l;
                if (!get_blob(&p, end, &pl, &pl_l)) return 0;
                if (!decode_plane(pl, pl_l, ws->s1 + acc, cnt[c], &ws->P[0], ws->tmp_b8)) return 0;
            }
            acc += cnt[c];
        }
        if (acc != m) return 0;
        const uint8_t *ex; size_t ex_l;
        if (!get_blob(&p, end, &ex, &ex_l) || p != end) return 0;
        unsigned cur[8]; memcpy(cur, off, sizeof(cur));
        unsigned pz = 0;
        for (unsigned s = 0; s < nsb; ++s) {
            unsigned base_c = (unsigned)sb_cls[s] * 2u;
            if (base_c >= nctx) return 0;
            unsigned i0 = s << 12, i1 = i0 + 4096u < m ? i0 + 4096u : m;
            for (unsigned i = i0; i < i1; ++i) {
                unsigned c = base_c + pz;
                unsigned sym = ws->s1[cur[c]++];
                ws->dt_s[i] = (uint16_t)sym;
                pz = (sym == 0);
            }
        }
        if (ex_l == 0) { prefix_sum_dt_fast(ws->dt_s, m, t0, t_out); return 1; }
        BitR br; br_init(&br, ex, ex_l);
        uint64_t t = t0; t_out[0] = t;
        for (unsigned i = 1; i < m; ++i) {
            unsigned s = ws->dt_s[i];
            t += s < 128u ? (uint64_t)s : dt_dec(s, &br);
            t_out[i] = t;
        }
        return 1;
    }
    return 0;
}

static size_t encode_spatial_section(uint8_t *out, const Event *tok, unsigned m, uint32_t W, uint32_t H, int level, uint8_t *chosen_mode) {
    uint16_t *xs = malloc((size_t)m * 2u), *ys = malloc((size_t)m * 2u);
    uint16_t *s1 = malloc((size_t)m * 2u), *s2 = malloc((size_t)m * 2u), *s3 = malloc((size_t)m * 2u);
    uint8_t *exbuf = malloc((size_t)m * 4u + 64u);
    uint8_t *pl = malloc((size_t)m * 2u + 16384u);
    uint8_t *cand = malloc((size_t)m * 8u + 65536u);
    uint8_t *best_b = malloc((size_t)m * 8u + 65536u);
    if (!xs || !ys || !s1 || !s2 || !s3 || !exbuf || !pl || !cand || !best_b) abort();

    for (unsigned i = 0; i < m; ++i) { xs[i] = tok[i].x; ys[i] = tok[i].y; }
    unsigned sy_cnt = 0;
    for (unsigned i = 1; i < m; ++i) sy_cnt += (ys[i] == ys[i - 1]);

    size_t best_len = 0;
    {
        size_t at = 0;
        size_t l1 = encode_plane(pl, xs, m, 1); at += put_blob(best_b + at, pl, l1);
        size_t l2 = encode_plane(pl, ys, m, 1); at += put_blob(best_b + at, pl, l2);
        best_len = at;
        *chosen_mode = SP_XY;
    }

    {
        for (unsigned i = 0; i < m; ++i) {
            int dx = i ? (int)xs[i] - (int)xs[i - 1] : (int)xs[i];
            int dy = i ? (int)ys[i] - (int)ys[i - 1] : (int)ys[i];
            s1[i] = zz16(dx);
            s2[i] = zz16(dy);
        }
        size_t cat = 0;
        size_t l1 = encode_plane(pl, s1, m, 1); cat += put_blob(cand + cat, pl, l1);
        size_t l2 = encode_plane(pl, s2, m, 1); cat += put_blob(cand + cat, pl, l2);
        if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_DXY; }
    }

    {
        const unsigned NSB_LIST[3] = { 1u, 4u, 8u };
        uint64_t *mru = malloc(65536u * 8u);
        if (!mru) abort();
        for (unsigned sh = 1u; sh <= 3u; ++sh) {
            unsigned step = 1u << sh, mask = step - 1u;
            unsigned tw = (W + step - 1u) >> sh, th = (H + step - 1u) >> sh;
            unsigned pw = pow2_bits(tw);
            size_t nt = (size_t)th << pw;
            if (nt > 65535u) continue;
            for (unsigned i = 0; i < m; ++i) {
                s1[i] = (uint16_t)(((ys[i] >> sh) << pw) | (xs[i] >> sh));
                s2[i] = (uint16_t)(((ys[i] & mask) << sh) | (xs[i] & mask));
            }
            uint8_t *pl_loc = malloc((size_t)m * 2u + 16384u);
            uint8_t *pl_mtf = malloc((size_t)m * 2u + 16384u);
            size_t l_loc = encode_plane_lv(pl_loc, s2, m, 0, level);
            size_t l_mtf = (size_t)-1;
            if (sh >= 2u) {
                memset(mru, 0xff, nt * 8u);
                for (unsigned i = 0; i < m; ++i) {
                    unsigned id = s1[i], loc = s2[i];
                    uint64_t w = mru[id];
                    unsigned k = 8u;
                    for (unsigned j = 0; j < 8u; ++j) if (((w >> (j << 3)) & 0xffu) == loc) { k = j; break; }
                    s3[i] = (uint16_t)(k < 8u ? k : 8u + loc);
                    uint64_t lm = MTF_LO[k];
                    mru[id] = (w & ~((lm << 8) | 0xffULL)) | ((w & lm) << 8) | (uint64_t)loc;
                }
                l_mtf = encode_plane_lv(pl_mtf, s3, m, 0, level);
            }
            int max_ni = (sh == 3u) ? 3 : 2;
            for (int ni = 0; ni < max_ni; ++ni) {
                unsigned nsb = NSB_LIST[ni];
                if (nsb > 1u && m < nsb * 2048u) continue;
                uint8_t *tbuf = malloc((size_t)m * 2u + 32768u);
                size_t tlen = 0;
                unsigned sb_len = (m + nsb - 1u) / nsb;
                for (unsigned b = 0; b < nsb; ++b) {
                    unsigned i0 = b * sb_len, i1 = i0 + sb_len < m ? i0 + sb_len : m;
                    size_t l1 = encode_plane_lv(pl, s1 + i0, i1 - i0, 0, level);
                    tlen += put_blob(tbuf + tlen, pl, l1);
                }
                {
                    size_t cat = 0;
                    cand[cat++] = (uint8_t)((sh << 4) | nsb);
                    cat += put_blob(cand + cat, pl_loc, l_loc);
                    memcpy(cand + cat, tbuf, tlen); cat += tlen;
                    if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_TILE_SUB; }
                }
                if (sh >= 2u && l_mtf < l_loc) {
                    size_t cat = 0;
                    cand[cat++] = (uint8_t)(0x80u | (sh << 4) | nsb);
                    cat += put_blob(cand + cat, pl_mtf, l_mtf);
                    memcpy(cand + cat, tbuf, tlen); cat += tlen;
                    size_t mm = (level >= 1 || (size_t)W * H <= 100000u) ? 0u : (size_t)(m / 128u);
                    if (cat + mm < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_TILE_SUB; }
                }
                free(tbuf);
            }
            free(pl_loc); free(pl_mtf);
        }
        free(mru);
    }

    if (H <= 2048u) {
        uint16_t *dx_sy = malloc((size_t)m * 2u), *dx_ns = malloc((size_t)m * 2u);
        uint8_t *pl_y = malloc((size_t)m * 2u + 16384u);
        for (unsigned use_dt0 = 0; use_dt0 < 2u; ++use_dt0) {
            uint16_t last_x[2048] = {0};
            unsigned n_sy = 0, n_ns = 0;
            uint16_t py = 0;
            for (unsigned i = 0; i < m; ++i) {
                unsigned x = xs[i], y = ys[i];
                unsigned dt0 = (i > 0 && tok[i].t == tok[i - 1].t);
                int dy = use_dt0 ? (dt0 ? ((int)y - (int)py) : (int)y) : (i ? ((int)y - (int)py) : (int)y);
                s1[i] = zz16(dy);
                uint16_t zdx = zz16((int)x - (int)last_x[y]);
                s2[i] = zdx;
                if (i > 0 && y == py) dx_sy[n_sy++] = zdx;
                else dx_ns[n_ns++] = zdx;
                last_x[y] = (uint16_t)x;
                py = (uint16_t)y;
            }
            size_t ly = encode_plane_lv(pl_y, s1, m, 1, level);

            {
                size_t cat = 0;
                cand[cat++] = (uint8_t)(use_dt0);
                cat += put_blob(cand + cat, pl_y, ly);
                size_t lx = encode_plane_lv(pl, s2, m, 1, level);
                cat += put_blob(cand + cat, pl, lx);
                if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_ROW_LASTX; }
            }
            if (level >= 1 && n_sy > 0 && n_ns > 0) {
                size_t cat = 0;
                cand[cat++] = (uint8_t)(use_dt0 | 2u);
                cat += put_blob(cand + cat, pl_y, ly);
                cat += put_vu(cand + cat, n_sy);
                size_t lx1 = encode_plane(pl, dx_sy, n_sy, 1); cat += put_blob(cand + cat, pl, lx1);
                size_t lx2 = encode_plane(pl, dx_ns, n_ns, 1); cat += put_blob(cand + cat, pl, lx2);
                if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_ROW_LASTX; }
            }
        }
        free(pl_y); free(dx_sy); free(dx_ns);
    }

    if (level >= 99) {
        unsigned nb_list[2] = { 8u, 16u };
        for (int bi = 0; bi < 2; ++bi) {
            unsigned NB = nb_list[bi];
            uint16_t *sy_f = s1, *dx_sy = s2, *y_ns = s3;
            uint16_t *x_band = malloc((size_t)m * 2u), *dy_ns = malloc((size_t)m * 2u);
            unsigned n_sy = 0, n_ns = 0, bcnt[16] = {0}, boff[16] = {0};
            for (unsigned i = 0; i < m; ++i) {
                if (i > 0 && ys[i] == ys[i - 1]) {
                    sy_f[i] = 1;
                    dx_sy[n_sy++] = zz16((int)xs[i] - (int)xs[i - 1]);
                } else {
                    sy_f[i] = 0;
                    y_ns[n_ns++] = ys[i];
                    unsigned b = (ys[i] * NB) / H; if (b >= NB) b = NB - 1u;
                    ++bcnt[b];
                }
            }
            unsigned acc = 0;
            for (unsigned b = 0; b < NB; ++b) { boff[b] = acc; acc += bcnt[b]; }
            unsigned bcur[16]; memcpy(bcur, boff, sizeof(bcur));
            for (unsigned i = 0; i < m; ++i) {
                if (!sy_f[i]) {
                    unsigned b = (ys[i] * NB) / H; if (b >= NB) b = NB - 1u;
                    x_band[bcur[b]++] = xs[i];
                }
            }
            for (unsigned i = 0; i < n_ns; ++i) {
                int dy = i ? (int)y_ns[i] - (int)y_ns[i - 1] : (int)y_ns[i];
                dy_ns[i] = zz16(dy);
            }
            size_t ly_raw = encode_plane(pl, y_ns, n_ns, 1);
            uint8_t *pl_dy = malloc((size_t)m * 2u + 16384u);
            size_t ly_dy = encode_plane(pl_dy, dy_ns, n_ns, 1);
            unsigned use_dy = (ly_dy + 2u < ly_raw) ? 1u : 0u;
            size_t cat = 0;
            cand[cat++] = (uint8_t)use_dy;
            size_t l_sy = encode_plane(pl, sy_f, m, 0); cat += put_blob(cand + cat, pl, l_sy);
            cat += put_vu(cand + cat, n_sy);
            if (n_sy) { size_t ld = encode_plane(pl, dx_sy, n_sy, 1); cat += put_blob(cand + cat, pl, ld); }
            if (use_dy) { cat += put_blob(cand + cat, pl_dy, ly_dy); }
            else { size_t ly = encode_plane(pl, y_ns, n_ns, 1); cat += put_blob(cand + cat, pl, ly); }
            for (unsigned b = 0; b < NB; ++b) {
                cat += put_vu(cand + cat, bcnt[b]);
                if (bcnt[b]) { size_t lx = encode_plane(pl, x_band + boff[b], bcnt[b], 1); cat += put_blob(cand + cat, pl, lx); }
            }
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = (NB == 8u ? SP_ROWBAND8 : SP_ROWBAND16); }
            free(x_band); free(dy_ns); free(pl_dy);
        }
    }

    if (sy_cnt * 10u >= m) {
        uint16_t *sy_all = malloc((size_t)m * 2u), *sy0 = malloc((size_t)m * 2u), *sy1 = malloc((size_t)m * 2u);
        uint16_t *dx_sy = malloc((size_t)m * 2u), *tid_ns = malloc((size_t)m * 2u), *loc_ns = malloc((size_t)m * 2u), *mtf_ns = malloc((size_t)m * 2u);
        uint64_t *mru = malloc(65536u * 8u);
        unsigned n0 = 0, n1 = 0, n_sy = 0, n_ns = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned dt0 = (i > 0 && tok[i].t == tok[i - 1].t);
            unsigned sy = (i > 0 && ys[i] == ys[i - 1]);
            sy_all[i] = (uint16_t)sy;
            if (dt0) sy1[n1++] = (uint16_t)sy; else sy0[n0++] = (uint16_t)sy;
            if (sy) dx_sy[n_sy++] = zz16((int)xs[i] - (int)xs[i - 1]);
            else { s1[n_ns] = xs[i]; s2[n_ns] = ys[i]; ++n_ns; }
        }
        uint8_t *h_single = malloc((size_t)m * 3u + 16384u);
        uint8_t *h_split = malloc((size_t)m * 3u + 16384u);
        uint8_t *pl_dx = malloc((size_t)m * 2u + 16384u);
        size_t l_dx = n_sy ? encode_plane_lv(pl_dx, dx_sy, n_sy, 1, level) : 0;

        size_t hs_len = 0;
        hs_len += put_vu(h_single + hs_len, n_sy);
        { size_t l = encode_plane_lv(pl, sy_all, m, 0, level); hs_len += put_blob(h_single + hs_len, pl, l); }
        if (n_sy) hs_len += put_blob(h_single + hs_len, pl_dx, l_dx);

        size_t hp_len = 0;
        hp_len += put_vu(h_split + hp_len, n0);
        hp_len += put_vu(h_split + hp_len, n1);
        hp_len += put_vu(h_split + hp_len, n_sy);
        if (n0) { size_t l = encode_plane_lv(pl, sy0, n0, 0, level); hp_len += put_blob(h_split + hp_len, pl, l); }
        if (n1) { size_t l = encode_plane_lv(pl, sy1, n1, 0, level); hp_len += put_blob(h_split + hp_len, pl, l); }
        if (n_sy) hp_len += put_blob(h_split + hp_len, pl_dx, l_dx);

        uint8_t *h_rle = malloc((size_t)m * 3u + 16384u);
        uint16_t *r0a = malloc((size_t)m * 2u), *r1a = malloc((size_t)m * 2u);
        unsigned nr0 = 0, nr1 = 0, rcur = sy_all[0], rrun = 1u;
        for (unsigned i = 1u; i < m; ++i) {
            if (sy_all[i] == rcur && rrun < 2047u) ++rrun;
            else {
                if (rcur == 0u) r0a[nr0++] = (uint16_t)rrun; else r1a[nr1++] = (uint16_t)rrun;
                rcur = sy_all[i]; rrun = 1u;
            }
        }
        if (rcur == 0u) r0a[nr0++] = (uint16_t)rrun; else r1a[nr1++] = (uint16_t)rrun;
        size_t hr_len = 0;
        h_rle[hr_len++] = (uint8_t)sy_all[0];
        hr_len += put_vu(h_rle + hr_len, nr0);
        hr_len += put_vu(h_rle + hr_len, nr1);
        hr_len += put_vu(h_rle + hr_len, n_sy);
        if (nr0) { size_t l = encode_plane_lv(pl, r0a, nr0, 1, level); hr_len += put_blob(h_rle + hr_len, pl, l); }
        if (nr1) { size_t l = encode_plane_lv(pl, r1a, nr1, 1, level); hr_len += put_blob(h_rle + hr_len, pl, l); }
        if (n_sy) hr_len += put_blob(h_rle + hr_len, pl_dx, l_dx);
        free(r0a); free(r1a);

        size_t sp_margin = (level >= 1) ? 0u : (size_t)(m / 128u);
        unsigned split_sy = (hp_len + sp_margin < hs_len) ? 1u : 0u;
        unsigned use_rle = 0u;
        const uint8_t *hdr_ro = split_sy ? h_split : h_single;
        size_t hlen = split_sy ? hp_len : hs_len;
        if (hr_len + 16u < hlen) { use_rle = 1u; split_sy = 0u; hdr_ro = h_rle; hlen = hr_len; }

        {
            for (unsigned i = 0; i < n_ns; ++i) s3[i] = zz16(i ? (int)s2[i] - (int)s2[i - 1] : (int)s2[i]);
            uint8_t *pl_y = malloc((size_t)n_ns * 2u + 16384u);
            uint8_t *pl_dy = malloc((size_t)n_ns * 2u + 16384u);
            size_t ly = encode_plane_lv(pl_y, s2, n_ns, 1, level);
            size_t ldy = encode_plane_lv(pl_dy, s3, n_ns, 1, level);
            unsigned use_dy = (ldy < ly) ? 1u : 0u;
            size_t cat = 0;
            cand[cat++] = (uint8_t)((use_rle << 7) | (split_sy << 3) | (use_dy << 2));
            memcpy(cand + cat, hdr_ro, hlen); cat += hlen;
            size_t lx = encode_plane_lv(pl, s1, n_ns, 1, level); cat += put_blob(cand + cat, pl, lx);
            if (use_dy) cat += put_blob(cand + cat, pl_dy, ldy);
            else cat += put_blob(cand + cat, pl_y, ly);
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_RO_TILE; }
            if (n_ns >= 4096u) {
                size_t cat4 = 0;
                cand[cat4++] = (uint8_t)((use_rle << 7) | (1u << 4) | (split_sy << 3) | (use_dy << 2));
                memcpy(cand + cat4, hdr_ro, hlen); cat4 += hlen;
                unsigned sbl = (n_ns + 3u) / 4u;
                for (unsigned b = 0; b < 4u; ++b) {
                    unsigned i0 = b * sbl, i1 = i0 + sbl < n_ns ? i0 + sbl : n_ns;
                    size_t lxb = encode_plane_lv(pl, s1 + i0, i1 - i0, 1, level);
                    cat4 += put_blob(cand + cat4, pl, lxb);
                    size_t lyb = encode_plane_lv(pl, (use_dy ? s3 : s2) + i0, i1 - i0, 1, level);
                    cat4 += put_blob(cand + cat4, pl, lyb);
                }
                if (cat4 < best_len) { best_len = cat4; memcpy(best_b, cand, cat4); *chosen_mode = SP_RO_TILE; }
            }
            free(pl_y); free(pl_dy);
        }

        const unsigned NSB_RO[4] = { 1u, 4u, 8u, 16u };
        for (unsigned sh = 1u; sh <= 3u; ++sh) {
            unsigned step = 1u << sh, mask = step - 1u;
            unsigned tw = (W + step - 1u) >> sh, th = (H + step - 1u) >> sh;
            unsigned pw = pow2_bits(tw);
            size_t nt = (size_t)th << pw;
            if (nt > 65535u) continue;
            for (unsigned i = 0; i < n_ns; ++i) {
                tid_ns[i] = (uint16_t)(((s2[i] >> sh) << pw) | (s1[i] >> sh));
                loc_ns[i] = (uint16_t)(((s2[i] & mask) << sh) | (s1[i] & mask));
            }
            uint8_t *pl_loc = malloc((size_t)n_ns * 2u + 16384u);
            uint8_t *pl_mtf = malloc((size_t)n_ns * 2u + 16384u);
            size_t l_loc = encode_plane_lv(pl_loc, loc_ns, n_ns, 0, level);
            size_t l_mtf = (size_t)-1;
            if (sh >= 2u) {
                memset(mru, 0xff, nt * 8u);
                for (unsigned i = 0; i < n_ns; ++i) {
                    unsigned id = tid_ns[i], loc = loc_ns[i];
                    uint64_t w = mru[id];
                    unsigned k = 8u;
                    for (unsigned j = 0; j < 8u; ++j) if (((w >> (j << 3)) & 0xffu) == loc) { k = j; break; }
                    mtf_ns[i] = (uint16_t)(k < 8u ? k : 8u + loc);
                    uint64_t lm = MTF_LO[k];
                    mru[id] = (w & ~((lm << 8) | 0xffULL)) | ((w & lm) << 8) | (uint64_t)loc;
                }
                l_mtf = encode_plane_lv(pl_mtf, mtf_ns, n_ns, 0, level);
            }
            int max_ni = (sh == 3u) ? 4 : ((sh == 2u) ? 3 : 2);
            for (int ni = 0; ni < max_ni; ++ni) {
                unsigned nsb = NSB_RO[ni];
                if (nsb > 1u && n_ns < nsb * 1024u) continue;
                uint8_t *tbuf = malloc((size_t)n_ns * 2u + 131072u);
                size_t tlen = 0;
                unsigned sb_len = (n_ns + nsb - 1u) / nsb;
                for (unsigned b = 0; b < nsb; ++b) {
                    unsigned i0 = b * sb_len, i1 = i0 + sb_len < n_ns ? i0 + sb_len : n_ns;
                    size_t lt = encode_plane_lv(pl, tid_ns + i0, i1 - i0, 0, level);
                    tlen += put_blob(tbuf + tlen, pl, lt);
                }
                {
                    size_t cat = 0;
                    cand[cat++] = (uint8_t)((use_rle << 7) | (ni << 4) | (split_sy << 3) | sh);
                    memcpy(cand + cat, hdr_ro, hlen); cat += hlen;
                    cat += put_blob(cand + cat, pl_loc, l_loc);
                    memcpy(cand + cat, tbuf, tlen); cat += tlen;
                    if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_RO_TILE; }
                }
                if (sh >= 2u && l_mtf < l_loc) {
                    size_t cat = 0;
                    cand[cat++] = (uint8_t)((use_rle << 7) | 0x40u | (ni << 4) | (split_sy << 3) | sh);
                    memcpy(cand + cat, hdr_ro, hlen); cat += hlen;
                    cat += put_blob(cand + cat, pl_mtf, l_mtf);
                    memcpy(cand + cat, tbuf, tlen); cat += tlen;
                    size_t mm = (level >= 1 || (size_t)W * H <= 100000u) ? 0u : (size_t)(m / 128u);
                    if (cat + mm < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_RO_TILE; }
                }
                free(tbuf);
            }
            free(pl_loc); free(pl_mtf);
        }
        free(sy_all); free(sy0); free(sy1); free(dx_sy); free(tid_ns); free(loc_ns); free(mtf_ns); free(mru);
        free(h_single); free(h_split); free(h_rle); free(pl_dx);
    }


    if (H <= 2048u && W <= 4096u) {
        uint32_t ycnt[2048];
        memset(ycnt, 0, H * 4u);
        for (unsigned i = 0; i < m; ++i) ++ycnt[ys[i]];
        unsigned top_rows[15];
        unsigned nt = 0;
        for (unsigned k = 0; k < 15u; ++k) {
            unsigned best_y = 0, best_c = 0;
            for (unsigned y = 0; y < H; ++y) {
                if (ycnt[y] > best_c) {
                    int used = 0;
                    for (unsigned u = 0; u < nt; ++u) if (top_rows[u] == y) { used = 1; break; }
                    if (!used) { best_c = ycnt[y]; best_y = y; }
                }
            }
            if (best_c * 32u >= m && best_c >= 256u) top_rows[nt++] = best_y;
            else break;
        }
        if (nt >= 2u) {
            uint8_t rmap[2048];
            memset(rmap, (int)nt, H);
            for (unsigned k = 0; k < nt; ++k) rmap[top_rows[k]] = (uint8_t)k;
            unsigned bcnt[16] = {0}, boff[16] = {0}, bcur[16] = {0};
            for (unsigned i = 0; i < m; ++i) ++bcnt[rmap[ys[i]]];
            unsigned acc = 0;
            for (unsigned b = 0; b <= nt; ++b) { boff[b] = acc; bcur[b] = acc; acc += bcnt[b]; }
            uint16_t *xb = malloc((size_t)m * 2u);
            for (unsigned i = 0; i < m; ++i) xb[bcur[rmap[ys[i]]]++] = xs[i];
            size_t cat = 0;
            cand[cat++] = (uint8_t)(1u | (nt << 1));
            for (unsigned k = 0; k < nt; ++k) { wr16(cand + cat, (uint16_t)top_rows[k]); cat += 2u; }
            size_t ly = encode_plane_lv(pl, ys, m, 1, level); cat += put_blob(cand + cat, pl, ly);
            for (unsigned b = 0; b <= nt; ++b) {
                cat += put_vu(cand + cat, bcnt[b]);
                if (bcnt[b]) { size_t lx = encode_plane_lv(pl, xb + boff[b], bcnt[b], 1, level); cat += put_blob(cand + cat, pl, lx); }
            }
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_ROWBAND_FAST; }
            free(xb);
        }
    }

    if (sy_cnt * 10u >= m && H <= 2048u && W <= 4096u) {
        uint16_t *sy_all = malloc((size_t)m * 2u), *sy0 = malloc((size_t)m * 2u), *sy1 = malloc((size_t)m * 2u);
        uint16_t *dx_sy = malloc((size_t)m * 2u), *y_ns = malloc((size_t)m * 2u), *x_ns = malloc((size_t)m * 2u);
        uint16_t *dy_ns = malloc((size_t)m * 2u), *dy_n = malloc((size_t)m * 2u), *dy_p = malloc((size_t)m * 2u);
        uint16_t *yx_c[4]; unsigned nyx[4] = {0};
        for (int c0 = 0; c0 < 4; ++c0) yx_c[c0] = malloc((size_t)m * 2u);
        uint16_t *dy_c8[8]; unsigned nd8[8] = {0};
        for (int c0 = 0; c0 < 8; ++c0) dy_c8[c0] = malloc((size_t)m * 2u);
        uint16_t *x_hi = malloc((size_t)m * 2u), *x_lo = malloc((size_t)m * 2u);
        unsigned n0 = 0, n1 = 0, n_sy = 0, n_ns = 0, ndn = 0, ndp = 0;
        int prev_dy = 0; uint16_t prev_y = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned dt0 = (i > 0 && tok[i].t == tok[i - 1].t);
            unsigned sy = (i > 0 && ys[i] == ys[i - 1]);
            sy_all[i] = (uint16_t)sy;
            if (dt0) sy1[n1++] = (uint16_t)sy; else sy0[n0++] = (uint16_t)sy;
            if (sy) {
                dx_sy[n_sy++] = zz16((int)xs[i] - (int)xs[i - 1]);
            } else {
                int dy = i ? (int)ys[i] - (int)prev_y : (int)ys[i];
                uint16_t zdy = zz16(dy);
                y_ns[n_ns] = ys[i];
                x_ns[n_ns] = xs[i];
                dy_ns[n_ns] = zdy;
                if (prev_dy < 0) dy_n[ndn++] = zdy; else dy_p[ndp++] = zdy;
                unsigned c4 = prev_y & 3u;
                yx_c[c4][nyx[c4]++] = (uint16_t)(ys[i] ^ prev_y);
                unsigned c8 = ((unsigned)(prev_dy < 0) << 2) | c4;
                dy_c8[c8][nd8[c8]++] = zdy;
                prev_dy = dy; prev_y = ys[i];
                ++n_ns;
            }
        }
        uint8_t *h_sy = malloc((size_t)m * 2u + 16384u);
        uint8_t *h_syp = malloc((size_t)m * 2u + 16384u);
        uint8_t *pl_dx = malloc((size_t)m * 2u + 16384u);
        size_t l_dx = n_sy ? encode_plane_lv(pl_dx, dx_sy, n_sy, 1, level) : 0;
        size_t l_sy1 = 0;
        l_sy1 += put_vu(h_sy + l_sy1, n_sy);
        { size_t l = encode_plane_lv(pl, sy_all, m, 0, level); l_sy1 += put_blob(h_sy + l_sy1, pl, l); }
        size_t l_sy2 = 0;
        l_sy2 += put_vu(h_syp + l_sy2, n0);
        l_sy2 += put_vu(h_syp + l_sy2, n1);
        l_sy2 += put_vu(h_syp + l_sy2, n_sy);
        if (n0) { size_t l = encode_plane_lv(pl, sy0, n0, 0, level); l_sy2 += put_blob(h_syp + l_sy2, pl, l); }
        if (n1) { size_t l = encode_plane_lv(pl, sy1, n1, 0, level); l_sy2 += put_blob(h_syp + l_sy2, pl, l); }
        unsigned split_sy = (l_sy2 + 16u < l_sy1) ? 1u : 0u;
        const uint8_t *sy_hdr = split_sy ? h_syp : h_sy;
        size_t sy_hlen = split_sy ? l_sy2 : l_sy1;

        uint8_t *pl_dy_best = malloc((size_t)n_ns * 4u + 65536u);
        uint8_t *pl_dy_tmp = malloc((size_t)n_ns * 4u + 65536u);
        unsigned ym_rb = 0u;
        size_t l_dy_best = 0;
        { size_t l = encode_plane_lv(pl, dy_ns, n_ns, 1, level); l_dy_best = put_blob(pl_dy_best, pl, l); }
        {
            size_t at = 0;
            at += put_vu(pl_dy_tmp + at, ndn);
            at += put_vu(pl_dy_tmp + at, ndp);
            if (ndn) { size_t l = encode_plane_lv(pl, dy_n, ndn, 1, level); at += put_blob(pl_dy_tmp + at, pl, l); }
            if (ndp) { size_t l = encode_plane_lv(pl, dy_p, ndp, 1, level); at += put_blob(pl_dy_tmp + at, pl, l); }
            if (at + 16u < l_dy_best) { l_dy_best = at; memcpy(pl_dy_best, pl_dy_tmp, at); ym_rb = 1u; }
        }
        {
            size_t at = 0;
            for (int c0 = 0; c0 < 4; ++c0) {
                at += put_vu(pl_dy_tmp + at, nyx[c0]);
                if (nyx[c0]) { size_t l = encode_plane_lv(pl, yx_c[c0], nyx[c0], 1, level); at += put_blob(pl_dy_tmp + at, pl, l); }
            }
            if (at + 16u < l_dy_best) { l_dy_best = at; memcpy(pl_dy_best, pl_dy_tmp, at); ym_rb = 2u; }
        }
        {
            size_t at = 0;
            for (int c0 = 0; c0 < 8; ++c0) {
                at += put_vu(pl_dy_tmp + at, nd8[c0]);
                if (nd8[c0]) { size_t l = encode_plane_lv(pl, dy_c8[c0], nd8[c0], 1, level); at += put_blob(pl_dy_tmp + at, pl, l); }
            }
            if (at + 32u < l_dy_best) { l_dy_best = at; memcpy(pl_dy_best, pl_dy_tmp, at); ym_rb = 3u; }
        }

        const unsigned nb_opts[3] = { 8u, 16u, 4u };
        const unsigned xsh_opts[3] = { 0u, 2u, 3u };
        unsigned nbi_list[3] = { 2u, 0u, 1u };
        unsigned max_nbi = (level == 0) ? 2u : 3u;
        unsigned min_xsi = (level == 0) ? 1u : 0u;
        for (unsigned nbk = 0; nbk < max_nbi; ++nbk) {
            unsigned nbi = nbi_list[nbk];
            unsigned NB = nb_opts[nbi];
            unsigned bcnt[16] = {0}, boff[16] = {0};
            for (unsigned i = 0; i < n_ns; ++i) {
                unsigned b = (y_ns[i] * NB) / H; if (b >= NB) b = NB - 1u;
                ++bcnt[b];
            }
            unsigned acc = 0;
            for (unsigned b = 0; b < NB; ++b) { boff[b] = acc; acc += bcnt[b]; }
            for (unsigned xsi = min_xsi; xsi < 3u; ++xsi) {
                unsigned xsh = xsh_opts[xsi];
                unsigned xmask = (1u << xsh) - 1u;
                unsigned bcur[16]; memcpy(bcur, boff, sizeof(bcur));
                for (unsigned i = 0; i < n_ns; ++i) {
                    unsigned b = (y_ns[i] * NB) / H; if (b >= NB) b = NB - 1u;
                    x_hi[bcur[b]++] = (uint16_t)(x_ns[i] >> xsh);
                    if (xsh) x_lo[i] = (uint16_t)(x_ns[i] & xmask);
                }
                size_t cat = 0;
                cand[cat++] = (uint8_t)((split_sy << 7) | (ym_rb << 5) | (xsi << 3) | (nbi << 1));
                memcpy(cand + cat, sy_hdr, sy_hlen); cat += sy_hlen;
                if (n_sy) cat += put_blob(cand + cat, pl_dx, l_dx);
                memcpy(cand + cat, pl_dy_best, l_dy_best); cat += l_dy_best;
                if (xsh) {
                    size_t llo = encode_plane_lv(pl, x_lo, n_ns, 0, level);
                    cat += put_blob(cand + cat, pl, llo);
                }
                for (unsigned b = 0; b < NB; ++b) {
                    cat += put_vu(cand + cat, bcnt[b]);
                    if (bcnt[b]) {
                        size_t lx = encode_plane_lv(pl, x_hi + boff[b], bcnt[b], xsh == 0u ? 1 : 0, level);
                        cat += put_blob(cand + cat, pl, lx);
                    }
                }
                if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_ROWBAND_FAST; }
            }
        }
        for (int c0 = 0; c0 < 4; ++c0) free(yx_c[c0]);
        for (int c0 = 0; c0 < 8; ++c0) free(dy_c8[c0]);
        free(sy_all); free(sy0); free(sy1); free(dx_sy); free(y_ns); free(x_ns);
        free(dy_ns); free(dy_n); free(dy_p); free(x_hi); free(x_lo);
        free(h_sy); free(h_syp); free(pl_dx); free(pl_dy_best); free(pl_dy_tmp);
    }

    if (H <= 2048u && W <= 4096u) {
        uint16_t *sy0 = malloc((size_t)m * 2u), *sy1 = malloc((size_t)m * 2u);
        uint16_t *y_ns = malloc((size_t)m * 2u), *y_dy = malloc((size_t)m * 2u), *y_mtf = malloc((size_t)m * 2u);
        unsigned n0 = 0, n1 = 0, n_ns = 0;
        uint16_t py = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned dt0 = (i > 0 && tok[i].t == tok[i - 1].t);
            unsigned sy = (i > 0 && ys[i] == py);
            if (dt0) sy1[n1++] = (uint16_t)sy; else sy0[n0++] = (uint16_t)sy;
            if (!sy) {
                y_ns[n_ns] = ys[i];
                y_dy[n_ns] = zz16(i ? (int)ys[i] - (int)py : (int)ys[i]);
                ++n_ns;
            }
            py = ys[i];
        }
        uint16_t ym[32]; for (unsigned k = 0; k < 32u; ++k) ym[k] = 0xffffu;
        uint16_t *miss_y = malloc((size_t)n_ns * 2u + 16u);
        unsigned n_my = 0;
        for (unsigned i = 0; i < n_ns; ++i) {
            uint16_t y = y_ns[i];
            unsigned k = 32u;
            for (unsigned u = 0; u < 32u; ++u) if (ym[u] == y) { k = u; break; }
            if (k < 32u) {
                y_mtf[i] = (uint16_t)k;
                for (unsigned u = k; u > 0; --u) ym[u] = ym[u - 1u];
                ym[0] = y;
            } else {
                y_mtf[i] = 32u;
                miss_y[n_my++] = y;
                for (unsigned u = 31u; u > 0; --u) ym[u] = ym[u - 1u];
                ym[0] = y;
            }
        }
        uint8_t *y_best_buf = malloc((size_t)n_ns * 4u + 32768u);
        size_t y_best_len = encode_plane_lv(pl, y_dy, n_ns, 1, level);
        unsigned ymode = 0u;
        { size_t at = put_blob(y_best_buf, pl, y_best_len); y_best_len = at; }
        if (level >= 1) {
            size_t at = 0;
            size_t l = encode_plane_lv(pl, y_mtf, n_ns, 0, level); at += put_blob(cand + at, pl, l);
            at += put_vu(cand + at, n_my);
            if (n_my) { size_t lm = encode_plane_lv(pl, miss_y, n_my, 1, level); at += put_blob(cand + at, pl, lm); }
            if (at < y_best_len) { y_best_len = at; memcpy(y_best_buf, cand, at); ymode = 2u; }
        }
        if (n_ns >= 4096u) {
            size_t at = 0;
            unsigned sb_len = (n_ns + 3u) / 4u;
            for (unsigned b = 0; b < 4u; ++b) {
                unsigned i0 = b * sb_len, i1 = i0 + sb_len < n_ns ? i0 + sb_len : n_ns;
                size_t l = encode_plane_lv(pl, y_ns + i0, i1 - i0, 1, level);
                at += put_blob(cand + at, pl, l);
            }
            if (at < y_best_len) { y_best_len = at; memcpy(y_best_buf, cand, at); ymode = 1u; }
        }
        {
            uint16_t *yx_c[4]; unsigned nyx[4] = {0};
            for (int c0 = 0; c0 < 4; ++c0) yx_c[c0] = malloc((size_t)n_ns * 2u + 16u);
            uint16_t pyx = 0;
            for (unsigned i = 0; i < n_ns; ++i) {
                unsigned c0 = pyx & 3u;
                yx_c[c0][nyx[c0]++] = (uint16_t)(y_ns[i] ^ pyx);
                pyx = y_ns[i];
            }
            size_t at = 0;
            for (int c0 = 0; c0 < 4; ++c0) {
                at += put_vu(cand + at, nyx[c0]);
                if (nyx[c0]) { size_t l = encode_plane_lv(pl, yx_c[c0], nyx[c0], 1, level); at += put_blob(cand + at, pl, l); }
            }
            if (at + 16u < y_best_len) { y_best_len = at; memcpy(y_best_buf, cand, at); ymode = 3u; }
            for (int c0 = 0; c0 < 4; ++c0) free(yx_c[c0]);
        }
        uint8_t *sy_hdr = malloc((size_t)m * 2u + 16384u);
        size_t sy_hlen = 0;
        sy_hlen += put_vu(sy_hdr + sy_hlen, n_ns);
        sy_hlen += put_vu(sy_hdr + sy_hlen, n0);
        sy_hlen += put_vu(sy_hdr + sy_hlen, n1);
        if (n0) { size_t l = encode_plane_lv(pl, sy0, n0, 0, level); sy_hlen += put_blob(sy_hdr + sy_hlen, pl, l); }
        if (n1) { size_t l = encode_plane_lv(pl, sy1, n1, 0, level); sy_hlen += put_blob(sy_hdr + sy_hlen, pl, l); }
        uint32_t rcnt[2048], roff[2048], rcur[2048];
        memset(rcnt, 0, H * 4u);
        for (unsigned i = 0; i < m; ++i) ++rcnt[ys[i]];
        uint32_t acc = 0;
        for (unsigned y = 0; y < H; ++y) { roff[y] = acc; acc += rcnt[y]; }
        uint16_t *xr = malloc((size_t)m * 2u), *xs_dx = malloc((size_t)m * 2u), *xs_mtf = malloc((size_t)m * 2u), *miss_dx = malloc((size_t)m * 2u);
        uint16_t *xs_m6 = malloc((size_t)m * 2u), *miss_dx6 = malloc((size_t)m * 2u);
        uint16_t *xs_pm6 = malloc((size_t)m * 2u), *miss_pm6 = malloc((size_t)m * 2u);
        if (W <= 1024u) {
            uint64_t *row6 = malloc((size_t)H * 8u);
            memset(row6, 0xff, (size_t)H * 8u);
            unsigned n_pm6 = 0;
            for (unsigned i = 0; i < m; ++i) {
                unsigned x = xs[i], y = ys[i];
                uint64_t mv = row6[y];
                unsigned kp = 6u;
                for (unsigned u = 0; u < 6u; ++u) if (((mv >> (u * 10u)) & 0x3ffu) == x) { kp = u; break; }
                xs_pm6[i] = (uint16_t)kp;
                if (kp == 6u) miss_pm6[n_pm6++] = (uint16_t)x;
                uint64_t l = MTF10_LO[kp];
                row6[y] = (mv & ~((l << 10) | 0x3ffULL)) | ((mv & l) << 10) | (uint64_t)x;
            }
            free(row6);
            size_t cat = 0;
            cand[cat++] = (uint8_t)((3u << 5) | (ymode << 1));
            memcpy(cand + cat, sy_hdr, sy_hlen); cat += sy_hlen;
            memcpy(cand + cat, y_best_buf, y_best_len); cat += y_best_len;
            size_t lx = encode_plane_lv(pl, xs_pm6, m, 0, level);
            cat += put_blob(cand + cat, pl, lx);
            cat += put_vu(cand + cat, n_pm6);
            if (n_pm6) { size_t lm = encode_plane_lv(pl, miss_pm6, n_pm6, 1, level); cat += put_blob(cand + cat, pl, lm); }
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_ROW_MTF32; }
        }
        for (unsigned xor1 = 0; xor1 < 2u; ++xor1) {
            if (xor1 && (W & 1u)) continue;
            memcpy(rcur, roff, H * 4u);
            for (unsigned i = 0; i < m; ++i) xr[rcur[ys[i]]++] = (uint16_t)(xs[i] ^ xor1);
            unsigned n_mx = 0, n_mx6 = 0;
            for (unsigned y = 0; y < H; ++y) {
                uint32_t a = roff[y], cnt = rcnt[y];
                if (!cnt) continue;
                uint16_t px = 0;
                uint16_t mv[32]; for (unsigned k = 0; k < 32u; ++k) mv[k] = 0xffffu;
                uint16_t m6[6]; for (unsigned k = 0; k < 6u; ++k) m6[k] = 0xffffu;
                for (uint32_t j = 0; j < cnt; ++j) {
                    uint16_t x = xr[a + j];
                    int dx = (int)x - (int)px;
                    xs_dx[a + j] = zz16(dx);
                    if (level >= 1) {
                        if (j > 0 && dx >= -4 && dx <= 4) {
                            xs_mtf[a + j] = (uint16_t)(dx + 4);
                            xs_m6[a + j] = (uint16_t)(dx + 4);
                            for (unsigned u = 31u; u > 0; --u) mv[u] = mv[u - 1u];
                            mv[0] = x;
                            for (unsigned u = 5u; u > 0; --u) m6[u] = m6[u - 1u];
                            m6[0] = x;
                        } else {
                            unsigned k = 32u;
                            for (unsigned u = 0; u < 32u; ++u) if (mv[u] == x) { k = u; break; }
                            if (k < 32u) {
                                xs_mtf[a + j] = (uint16_t)(9u + k);
                                for (unsigned u = k; u > 0; --u) mv[u] = mv[u - 1u];
                                mv[0] = x;
                            } else {
                                xs_mtf[a + j] = 41u;
                                miss_dx[n_mx++] = zz16(dx);
                                for (unsigned u = 31u; u > 0; --u) mv[u] = mv[u - 1u];
                                mv[0] = x;
                            }
                            unsigned k6 = 6u;
                            for (unsigned u = 0; u < 6u; ++u) if (m6[u] == x) { k6 = u; break; }
                            if (k6 < 6u) {
                                xs_m6[a + j] = (uint16_t)(9u + k6);
                                for (unsigned u = k6; u > 0; --u) m6[u] = m6[u - 1u];
                                m6[0] = x;
                            } else {
                                xs_m6[a + j] = 15u;
                                miss_dx6[n_mx6++] = zz16(dx);
                                for (unsigned u = 5u; u > 0; --u) m6[u] = m6[u - 1u];
                                m6[0] = x;
                            }
                        }
                    }
                    px = x;
                }
            }
            for (unsigned xm = 0; xm < 3u; ++xm) {
                if ((xm == 1u || xm == 2u) && level == 0) continue;
                if (xm == 2u && W > 1024u) continue;
                size_t cat = 0;
                cand[cat++] = (uint8_t)((xm << 5) | (ymode << 1) | xor1);
                memcpy(cand + cat, sy_hdr, sy_hlen); cat += sy_hlen;
                memcpy(cand + cat, y_best_buf, y_best_len); cat += y_best_len;
                if (xm == 0u) {
                    size_t lx = encode_plane_lv(pl, xs_dx, m, 1, level);
                    cat += put_blob(cand + cat, pl, lx);
                } else if (xm == 1u) {
                    size_t lx = encode_plane_lv(pl, xs_mtf, m, 0, level);
                    cat += put_blob(cand + cat, pl, lx);
                    cat += put_vu(cand + cat, n_mx);
                    if (n_mx) { size_t lm = encode_plane_lv(pl, miss_dx, n_mx, 1, level); cat += put_blob(cand + cat, pl, lm); }
                } else {
                    size_t lx = encode_plane_lv(pl, xs_m6, m, 0, level);
                    cat += put_blob(cand + cat, pl, lx);
                    cat += put_vu(cand + cat, n_mx6);
                    if (n_mx6) { size_t lm = encode_plane_lv(pl, miss_dx6, n_mx6, 1, level); cat += put_blob(cand + cat, pl, lm); }
                }
                if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_ROW_MTF32; }
            }
        }
        free(sy0); free(sy1);
        free(y_ns); free(y_dy); free(y_mtf); free(miss_y); free(y_best_buf); free(sy_hdr);
        free(xr); free(xs_dx); free(xs_mtf); free(miss_dx); free(xs_m6); free(miss_dx6); free(xs_pm6); free(miss_pm6);
    }

    if (level >= 1 && m >= 256u && H <= 1024u && W <= 2048u) {
        unsigned NW = (W + 63u) >> 6;
        size_t gsz = (size_t)H * NW;
        uint8_t *sy_b = malloc(m), *sy_c = malloc(m);
        uint16_t *rsym = malloc((size_t)m * 2u);
        uint8_t *rex_b = malloc((size_t)m * 4u + 64u);
        BitW rbw; bw_init(&rbw, rex_b);
        unsigned n_ns = 0, rr = 0, nr = 0, prev_sy = 0;
        uint16_t py = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned y = ys[i], dt0 = (i > 0 && tok[i].t == tok[i - 1].t);
            unsigned sy = (i > 0 && y == py);
            sy_b[i] = (uint8_t)sy;
            sy_c[i] = (uint8_t)((dt0 << 1) | prev_sy);
            if (sy) { ++rr; }
            else {
                if (i > 0) { uint64_t ev = 0; unsigned eb = 0; rsym[nr++] = (uint16_t)dt_fine_enc(rr, &ev, &eb); bw_put64(&rbw, ev, eb); }
                rr = 0u; ++n_ns;
            }
            py = (uint16_t)y; prev_sy = sy;
        }
        { uint64_t ev = 0; unsigned eb = 0; rsym[nr++] = (uint16_t)dt_fine_enc(rr, &ev, &eb); bw_put64(&rbw, ev, eb); }
        size_t rex_len = bw_finish(&rbw);
        uint8_t *sy_buf = malloc((size_t)m * 2u + 32768u);
        uint8_t *sy_tmp = malloc((size_t)m * 2u + 32768u);
        unsigned best_sym = 0u;
        size_t best_syl = 0;
        {
            size_t at = put_vu(sy_buf, n_ns);
            at += encode_bin_q8(sy_buf + at, sy_b, sy_c, m, 4u, level, pl);
            best_syl = at;
        }
        {
            size_t at = put_vu(sy_tmp, n_ns);
            size_t l = encode_plane_lv(pl, rsym, nr, 0, level);
            at += put_blob(sy_tmp + at, pl, l);
            at += put_blob(sy_tmp + at, rex_b, rex_len);
            if (at < best_syl) { best_syl = at; memcpy(sy_buf, sy_tmp, at); best_sym = 1u; }
        }
        free(sy_b); free(sy_c); free(rsym); free(rex_b); free(sy_tmp);

        uint16_t *y_sym = malloc((size_t)n_ns * 2u + 16u);
        uint8_t *y_ctx = malloc(n_ns + 16u);
        uint8_t *y_best = malloc((size_t)n_ns * 4u + 65536u);
        uint8_t *y_tmp = malloc((size_t)n_ns * 4u + 65536u);
        unsigned best_ym = 0u;
        size_t best_yl = (size_t)-1;
        {
            uint64_t rh0[16]={0}, rh1[16]={0}, rw0[16]={0}, rw1[16]={0}, rl0[16]={0}, rl1[16]={0};
            uint16_t next_y[1024]; memset(next_y, 0xff, sizeof(next_y));
            unsigned j = 0; py = 0;
            for (unsigned i = 0; i < m; ++i) {
                if (i > 0 && (i & 255u) == 0u) { memcpy(rh1, rh0, sizeof(rh0)); memset(rh0, 0, sizeof(rh0)); }
                if (i > 0 && (i & 2047u) == 0u) { memcpy(rw1, rw0, sizeof(rw0)); memset(rw0, 0, sizeof(rw0)); }
                if (i > 0 && (i & 16383u) == 0u) { memcpy(rl1, rl0, sizeof(rl0)); memset(rl0, 0, sizeof(rl0)); }
                unsigned y = ys[i], dt0 = (i > 0 && tok[i].t == tok[i - 1].t);
                if (i == 0 || y != py) {
                    int dy = (i > 0) ? ((int)y - (int)py) : 9999;
                    unsigned rc = 0;
                    unsigned rk = rank_rows_s(y, H, rh0, rh1, rw0, rw1, rl0, rl1, &rc);
                    if (i > 0 && next_y[py] == y) y_sym[j] = 0u;
                    else if (dy >= -4 && dy <= 4 && dy != 0) y_sym[j] = (uint16_t)(1 + (dy < 0 ? (dy + 4) : (dy + 3)));
                    else y_sym[j] = (uint16_t)(9u + rk);
                    y_ctx[j] = (uint8_t)(dt0 * 3u + rc);
                    if (i > 0) next_y[py] = (uint16_t)y;
                    ++j;
                }
                uint64_t yb = 1ULL << (y & 63u);
                rh0[y >> 6] |= yb; rw0[y >> 6] |= yb; rl0[y >> 6] |= yb;
                py = (uint16_t)y;
            }
            size_t at = encode_ctx_planes(y_tmp, y_sym, y_ctx, n_ns, 6u, 1, level, pl);
            if (at < best_yl) { best_yl = at; memcpy(y_best, y_tmp, at); best_ym = 0u; }

            memset(rh0, 0, sizeof(rh0)); memset(rh1, 0, sizeof(rh1));
            unsigned prev_dys = 2u; py = 0; j = 0;
            unsigned NWy = (H + 63u) >> 6;
            for (unsigned i = 0; i < m; ++i) {
                if (i > 0 && (i & 255u) == 0u) { memcpy(rh1, rh0, sizeof(rh0)); memset(rh0, 0, sizeof(rh0)); }
                unsigned y = ys[i];
                if (i == 0 || y != py) {
                    unsigned pop = 0;
                    for (unsigned w = 0; w < NWy; ++w) pop += (unsigned)__builtin_popcountll(rh0[w] | rh1[w]);
                    unsigned rc2 = (pop > 32u) ? 1u : 0u;
                    y_ctx[j++] = (uint8_t)(prev_dys * 2u + rc2);
                    int dy = (i > 0) ? ((int)y - (int)py) : 9999;
                    prev_dys = (dy == -1) ? 0u : (dy == 1 ? 1u : 2u);
                }
                rh0[y >> 6] |= 1ULL << (y & 63u);
                py = (uint16_t)y;
            }
            at = encode_ctx_planes(y_tmp, y_sym, y_ctx, n_ns, 6u, 1, level, pl);
            if (at < best_yl) { best_yl = at; memcpy(y_best, y_tmp, at); best_ym = 1u; }
        }
        {
            unsigned j = 0; int pdy = 0; py = 0;
            for (unsigned i = 0; i < m; ++i) {
                unsigned y = ys[i];
                if (i == 0 || y != py) {
                    int dy = (i > 0) ? ((int)y - (int)py) : (int)y;
                    y_sym[j] = (uint16_t)((dy + (int)H) % (int)H);
                    y_ctx[j] = (uint8_t)((((unsigned)(pdy < 0)) << 2) | (py & 3u));
                    ++j; pdy = (i > 0) ? dy : 0;
                }
                py = (uint16_t)y;
            }
            size_t at = encode_ctx_planes(y_tmp, y_sym, y_ctx, n_ns, 8u, 1, level, pl);
            if (at < best_yl) { best_yl = at; memcpy(y_best, y_tmp, at); best_ym = 2u; }
        }
        for (unsigned use_xor = 0; use_xor < 2u; ++use_xor) {
            unsigned j = 0, pd6 = 5u; py = 0;
            for (unsigned i = 0; i < m; ++i) {
                unsigned y = ys[i];
                if (i == 0 || y != py) {
                    int dy = (i > 0) ? ((int)y - (int)py) : (int)y;
                    y_sym[j] = use_xor ? (uint16_t)(y ^ py) : (uint16_t)((dy + (int)H) % (int)H);
                    y_ctx[j] = (uint8_t)(pd6 * 4u + (py & 3u));
                    ++j;
                    int d0 = (i > 0) ? dy : 0;
                    pd6 = (d0 == 1) ? 0u : (d0 == -1 ? 1u : (d0 >= 2 && d0 <= 8 ? 2u : (d0 <= -2 && d0 >= -8 ? 3u : (d0 > 0 ? 4u : 5u))));
                }
                py = (uint16_t)y;
            }
            size_t at = encode_ctx_planes(y_tmp, y_sym, y_ctx, n_ns, 24u, 1, level, pl);
            if (at < best_yl) { best_yl = at; memcpy(y_best, y_tmp, at); best_ym = 3u + use_xor; }
        }
        free(y_sym); free(y_ctx); free(y_tmp);

        uint64_t *gh0 = calloc(gsz, 8u), *gh1 = calloc(gsz, 8u);
        uint64_t *gw0 = calloc(gsz, 8u), *gw1 = calloc(gsz, 8u);
        uint64_t *gl0 = calloc(gsz, 8u), *gl1 = calloc(gsz, 8u);
        uint32_t *sh0 = calloc(H, 4u), *sh1 = calloc(H, 4u);
        uint32_t *sw0 = calloc(H, 4u), *sw1 = calloc(H, 4u);
        uint32_t *sl0 = calloc(H, 4u), *sl1 = calloc(H, 4u);
        uint8_t *dx_hit = malloc(m), *dx_hctx = malloc(m);
        uint16_t *dx_sym = malloc((size_t)m * 2u); uint8_t *dx_ctx = malloc(m);
        uint16_t *seg_sym = malloc((size_t)m * 2u); uint8_t *seg_ctx = malloc(m);
        uint16_t *bit_sym = malloc((size_t)m * 2u); uint8_t *bit_ctx = malloc(m);
        uint8_t *x_best = malloc((size_t)m * 4u + 65536u);
        uint8_t *x_tmp = malloc((size_t)m * 4u + 65536u);
        unsigned best_xmode = 0u;
        size_t best_xl = (size_t)-1;
        uint32_t s_allow = (NW == 32u) ? 0xffffffffu : ((1u << NW) - 1u);

        for (unsigned xor1 = 0; xor1 < 2u; ++xor1) {
            if (xor1 && (W & 1u)) continue;
            for (unsigned wf_first = 0; wf_first < 2u; ++wf_first) {
                memset(gh0, 0, gsz * 8u); memset(gh1, 0, gsz * 8u);
                memset(gw0, 0, gsz * 8u); memset(gw1, 0, gsz * 8u);
                memset(gl0, 0, gsz * 8u); memset(gl1, 0, gsz * 8u);
                memset(sh0, 0, H * 4u); memset(sh1, 0, H * 4u);
                memset(sw0, 0, H * 4u); memset(sw1, 0, H * 4u);
                memset(sl0, 0, H * 4u); memset(sl1, 0, H * 4u);
                int32_t row_lx[1024]; for (unsigned yy = 0; yy < H; ++yy) row_lx[yy] = -1;
                unsigned n_dx = 0, n_wf = 0, pdx1 = 0;
                uint16_t px = 0; py = 0;
                for (unsigned i = 0; i < m; ++i) {
                    if (i > 0 && (i & 511u) == 0u) {
                        uint64_t *t = gh1; gh1 = gh0; gh0 = t; memset(gh0, 0, gsz * 8u);
                        uint32_t *ts = sh1; sh1 = sh0; sh0 = ts; memset(sh0, 0, H * 4u);
                    }
                    if (i > 0 && (i & 4095u) == 0u) {
                        uint64_t *t = gw1; gw1 = gw0; gw0 = t; memset(gw0, 0, gsz * 8u);
                        uint32_t *ts = sw1; sw1 = sw0; sw0 = ts; memset(sw0, 0, H * 4u);
                    }
                    if (i > 0 && (i & 32767u) == 0u) {
                        uint64_t *t = gl1; gl1 = gl0; gl0 = t; memset(gl0, 0, gsz * 8u);
                        uint32_t *ts = sl1; sl1 = sl0; sl0 = ts; memset(sl0, 0, H * 4u);
                    }
                    unsigned x = xs[i] ^ xor1;
                    unsigned y = ys[i];
                    unsigned sy = (i > 0 && y == py);
                    unsigned dt0 = (i > 0 && tok[i].t == tok[i - 1].t);
                    int32_t rlx = row_lx[y];
                    int dx_prev = (sy || rlx < 0) ? ((int)x - (int)px) : ((int)x - rlx);
                    unsigned use_dx = (i > 0 && dx_prev >= -8 && dx_prev <= 15);
                    dx_hit[i] = (uint8_t)use_dx;
                    dx_hctx[i] = (uint8_t)((pdx1 << 3) | (sy << 2) | (dt0 << 1) | (rlx >= 0));
                    if (use_dx) {
                        dx_sym[n_dx] = (uint16_t)(dx_prev + 8);
                        dx_ctx[n_dx] = (uint8_t)((sy << 1) | dt0);
                        ++n_dx;
                    } else {
                        unsigned s = x >> 6, bit = x & 63u;
                        uint32_t s_cur = sh0[y] | sh1[y];
                        uint32_t s_h = s_cur | (y > 0 ? (sh0[y - 1u] | sh1[y - 1u]) : 0u) | (y + 1u < H ? (sh0[y + 1u] | sh1[y + 1u]) : 0u);
                        uint32_t s_w = (sw0[y] | sw1[y]) | (y > 0 ? (sw0[y - 1u] | sw1[y - 1u]) : 0u) | (y + 1u < H ? (sw0[y + 1u] | sw1[y + 1u]) : 0u);
                        uint32_t s_l = (sl0[y] | sl1[y]) | (y > 0 ? (sl0[y - 1u] | sl1[y - 1u]) : 0u) | (y + 1u < H ? (sl0[y + 1u] | sl1[y + 1u]) : 0u);
                        unsigned sc = 0;
                        unsigned srk = rank64_5t(s, s_cur, s_h, sw0[y] | sw1[y], s_w, s_l, s_allow, &sc);
                        seg_sym[n_wf] = (uint16_t)srk;
                        seg_ctx[n_wf] = (uint8_t)(sc > 2u ? 2u : sc);
                        uint64_t allow = (s + 1u == NW && (W & 63u)) ? ((1ULL << (W & 63u)) - 1ULL) : ~0ULL;
                        uint64_t mh = gh0[(size_t)y * NW + s] | gh1[(size_t)y * NW + s];
                        uint64_t wh = wf_dilate3(gh0, gh1, y, s, NW, H);
                        uint64_t mw = gw0[(size_t)y * NW + s] | gw1[(size_t)y * NW + s];
                        uint64_t ww = wf_dilate3(gw0, gw1, y, s, NW, H);
                        uint64_t ml = gl0[(size_t)y * NW + s] | gl1[(size_t)y * NW + s];
                        uint64_t w5 = ww | (ww << 1) | (ww >> 1);
                        unsigned bc = 0;
                        uint64_t b0 = wf_first ? (wh & ~mh) : mh;
                        uint64_t b1 = wf_first ? mh : (wh & ~mh);
                        unsigned brk = rank64_5t(bit, b0, b1, mw | ww, w5, ml, allow, &bc);
                        bit_sym[n_wf] = (uint16_t)brk;
                        bit_ctx[n_wf] = (uint8_t)bc;
                        ++n_wf;
                    }
                    pdx1 = (use_dx && (dx_prev == 1 || dx_prev == 0));
                    unsigned s = x >> 6, bit = x & 63u;
                    uint64_t bm = 1ULL << bit;
                    gh0[(size_t)y * NW + s] |= bm; gw0[(size_t)y * NW + s] |= bm; gl0[(size_t)y * NW + s] |= bm;
                    sh0[y] |= 1u << s; sw0[y] |= 1u << s; sl0[y] |= 1u << s;
                    row_lx[y] = (int32_t)x;
                    px = (uint16_t)x; py = (uint16_t)y;
                }
                size_t at = encode_bin_q8(x_tmp, dx_hit, dx_hctx, m, 16u, level, pl);
                at += put_vu(x_tmp + at, n_dx);
                if (n_dx) at += encode_ctx_planes(x_tmp + at, dx_sym, dx_ctx, n_dx, 4u, 0, level, pl);
                if (n_wf) {
                    at += encode_ctx_planes(x_tmp + at, seg_sym, seg_ctx, n_wf, 3u, 0, level, pl);
                    at += encode_ctx_planes(x_tmp + at, bit_sym, bit_ctx, n_wf, 4u, 0, level, pl);
                }
                if (at < best_xl) { best_xl = at; memcpy(x_best, x_tmp, at); best_xmode = (wf_first << 1) | xor1; }
            }
        }
        {
            uint16_t r8[1024][8];
            for (unsigned yy = 0; yy < H; ++yy) for (int k = 0; k < 8; ++k) r8[yy][k] = 0xffffu;
            memset(gh0, 0, gsz * 8u); memset(gh1, 0, gsz * 8u);
            memset(gw0, 0, gsz * 8u); memset(gw1, 0, gsz * 8u);
            memset(gl0, 0, gsz * 8u); memset(gl1, 0, gsz * 8u);
            memset(sh0, 0, H * 4u); memset(sh1, 0, H * 4u);
            memset(sw0, 0, H * 4u); memset(sw1, 0, H * 4u);
            memset(sl0, 0, H * 4u); memset(sl1, 0, H * 4u);
            unsigned n_wf = 0; py = 0;
            for (unsigned i = 0; i < m; ++i) {
                if (i > 0 && (i & 511u) == 0u) {
                    uint64_t *t = gh1; gh1 = gh0; gh0 = t; memset(gh0, 0, gsz * 8u);
                    uint32_t *ts = sh1; sh1 = sh0; sh0 = ts; memset(sh0, 0, H * 4u);
                }
                if (i > 0 && (i & 4095u) == 0u) {
                    uint64_t *t = gw1; gw1 = gw0; gw0 = t; memset(gw0, 0, gsz * 8u);
                    uint32_t *ts = sw1; sw1 = sw0; sw0 = ts; memset(sw0, 0, H * 4u);
                }
                if (i > 0 && (i & 32767u) == 0u) {
                    uint64_t *t = gl1; gl1 = gl0; gl0 = t; memset(gl0, 0, gsz * 8u);
                    uint32_t *ts = sl1; sl1 = sl0; sl0 = ts; memset(sl0, 0, H * 4u);
                }
                unsigned x = xs[i], y = ys[i];
                unsigned sy = (i > 0 && y == py);
                unsigned dt0 = (i > 0 && tok[i].t == tok[i - 1].t);
                int hit = -1;
                for (int k = 0; k < 8; ++k) if (r8[y][k] == x) { hit = k; break; }
                dx_ctx[i] = (uint8_t)((sy << 1) | dt0);
                if (hit >= 0) {
                    dx_sym[i] = (uint16_t)hit;
                    for (int k = hit; k > 0; --k) r8[y][k] = r8[y][k - 1];
                    r8[y][0] = (uint16_t)x;
                } else {
                    dx_sym[i] = 8u;
                    unsigned s = x >> 6, bit = x & 63u;
                    uint32_t s_cur = sh0[y] | sh1[y];
                    uint32_t s_h = s_cur | (y > 0 ? (sh0[y - 1u] | sh1[y - 1u]) : 0u) | (y + 1u < H ? (sh0[y + 1u] | sh1[y + 1u]) : 0u);
                    uint32_t s_w = (sw0[y] | sw1[y]) | (y > 0 ? (sw0[y - 1u] | sw1[y - 1u]) : 0u) | (y + 1u < H ? (sw0[y + 1u] | sw1[y + 1u]) : 0u);
                    uint32_t s_l = (sl0[y] | sl1[y]) | (y > 0 ? (sl0[y - 1u] | sl1[y - 1u]) : 0u) | (y + 1u < H ? (sl0[y + 1u] | sl1[y + 1u]) : 0u);
                    unsigned sc = 0;
                    unsigned srk = rank64_5t(s, s_cur, s_h, sw0[y] | sw1[y], s_w, s_l, s_allow, &sc);
                    seg_sym[n_wf] = (uint16_t)srk;
                    seg_ctx[n_wf] = (uint8_t)(sc > 2u ? 2u : sc);
                    uint64_t allow = (s + 1u == NW && (W & 63u)) ? ((1ULL << (W & 63u)) - 1ULL) : ~0ULL;
                    uint64_t mh = gh0[(size_t)y * NW + s] | gh1[(size_t)y * NW + s];
                    uint64_t wh = wf_dilate3(gh0, gh1, y, s, NW, H);
                    uint64_t mw = gw0[(size_t)y * NW + s] | gw1[(size_t)y * NW + s];
                    uint64_t ww = wf_dilate3(gw0, gw1, y, s, NW, H);
                    uint64_t ml = gl0[(size_t)y * NW + s] | gl1[(size_t)y * NW + s];
                    uint64_t w5 = ww | (ww << 1) | (ww >> 1);
                    unsigned bc = 0;
                    unsigned brk = rank64_5t(bit, mh, wh & ~mh, mw | ww, w5, ml, allow, &bc);
                    bit_sym[n_wf] = (uint16_t)brk;
                    bit_ctx[n_wf] = (uint8_t)bc;
                    ++n_wf;
                    for (int k = 7; k > 0; --k) r8[y][k] = r8[y][k - 1];
                    r8[y][0] = (uint16_t)x;
                }
                unsigned s = x >> 6, bit = x & 63u;
                uint64_t bm = 1ULL << bit;
                gh0[(size_t)y * NW + s] |= bm; gw0[(size_t)y * NW + s] |= bm; gl0[(size_t)y * NW + s] |= bm;
                sh0[y] |= 1u << s; sw0[y] |= 1u << s; sl0[y] |= 1u << s;
                py = (uint16_t)y;
            }
            size_t at = encode_ctx_planes(x_tmp, dx_sym, dx_ctx, m, 4u, 0, level, pl);
            at += put_vu(x_tmp + at, n_wf);
            if (n_wf) {
                at += encode_ctx_planes(x_tmp + at, seg_sym, seg_ctx, n_wf, 3u, 0, level, pl);
                at += encode_ctx_planes(x_tmp + at, bit_sym, bit_ctx, n_wf, 4u, 0, level, pl);
            }
            if (at < best_xl) { best_xl = at; memcpy(x_best, x_tmp, at); best_xmode = 4u; }
        }
        {
            uint32_t ycnt[1024] = {0};
            for (unsigned i = 0; i < m; ++i) ++ycnt[ys[i]];
            unsigned top[15], nt = 0;
            for (unsigned k = 0; k < 15u; ++k) {
                unsigned by0 = 0, bc0 = 0;
                for (unsigned y = 0; y < H; ++y) if (ycnt[y] > bc0) {
                    int used = 0; for (unsigned u = 0; u < nt; ++u) if (top[u] == y) used = 1;
                    if (!used) { bc0 = ycnt[y]; by0 = y; }
                }
                if (bc0 * 32u >= m && bc0 >= 256u) top[nt++] = by0; else break;
            }
            if (nt >= 2u) {
                uint8_t rmap[1024]; memset(rmap, (int)nt, H);
                for (unsigned k = 0; k < nt; ++k) rmap[top[k]] = (uint8_t)k;
                for (unsigned i = 0; i < m; ++i) dx_ctx[i] = rmap[ys[i]];
                size_t at = 0;
                x_tmp[at++] = (uint8_t)nt;
                for (unsigned k = 0; k < nt; ++k) { wr16(x_tmp + at, (uint16_t)top[k]); at += 2u; }
                at += encode_ctx_planes(x_tmp + at, xs, dx_ctx, m, nt + 1u, 1, level, pl);
                if (at < best_xl) { best_xl = at; memcpy(x_best, x_tmp, at); best_xmode = 6u; }
            }
        }
        size_t cat = 0;
        cand[cat++] = (uint8_t)((best_sym & 1u) | ((best_ym & 7u) << 1) | ((best_xmode & 7u) << 4));
        memcpy(cand + cat, sy_buf, best_syl); cat += best_syl;
        memcpy(cand + cat, y_best, best_yl); cat += best_yl;
        memcpy(cand + cat, x_best, best_xl); cat += best_xl;
        if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_ROW_WF64; }
        free(sy_buf); free(y_best); free(x_best); free(x_tmp);
        free(gh0); free(gh1); free(gw0); free(gw1); free(gl0); free(gl1);
        free(sh0); free(sh1); free(sw0); free(sw1); free(sl0); free(sl1);
        free(dx_hit); free(dx_hctx); free(dx_sym); free(dx_ctx);
        free(seg_sym); free(seg_ctx); free(bit_sym); free(bit_ctx);
    }

    if (level >= 99) {
        unsigned T8W = (W + 7u) / 8u, T8H = (H + 7u) / 8u;
        size_t N8 = (size_t)T8W * T8H;
        uint64_t *m8_c = calloc(N8, 8u), *m8_p = calloc(N8, 8u);
        uint16_t *tc = malloc((size_t)m * 2u), *tp = malloc((size_t)m * 2u);
        const unsigned EP_LIST[3] = { 2048u, 4096u, 16384u };
        uint8_t *rctx = malloc(m);
        uint16_t *t8_ns = malloc((size_t)m * 2u), *r8_ns = malloc((size_t)m * 2u), *dx_sy = malloc((size_t)m * 2u);
        uint8_t *cr = malloc((size_t)m * 3u + 16384u);
        unsigned use_ro = (sy_cnt * 10u >= m) ? 1u : 0u;
        for (int ei = 0; ei < 3; ++ei) {
            unsigned EP = EP_LIST[ei];
            for (unsigned wf_first = 0; wf_first < 2u; ++wf_first) {
                memset(m8_c, 0, N8 * 8u); memset(m8_p, 0, N8 * 8u);
                unsigned ntc = 0, ntp = 0, n_sy = 0, n_ns = 0;
                BitW bw; bw_init(&bw, exbuf);
                for (unsigned i = 0; i < m; ++i) {
                    if (i > 0 && (i & (EP - 1u)) == 0) {
                        for (unsigned k = 0; k < ntp; ++k) m8_p[tp[k]] = 0;
                        uint64_t *tm = m8_p; m8_p = m8_c; m8_c = tm;
                        uint16_t *tt = tp; tp = tc; tc = tt;
                        ntp = ntc; ntc = 0;
                    }
                    unsigned x = xs[i], y = ys[i];
                    unsigned tx = x >> 3, ty = y >> 3;
                    size_t id8 = (size_t)ty * T8W + tx;
                    unsigned p8 = ((y & 7u) << 3) | (x & 7u);
                    if (use_ro && i > 0 && y == ys[i - 1]) {
                        s1[i] = 1;
                        uint64_t ev = 0; unsigned eb = 0;
                        dx_sy[n_sy++] = (uint16_t)sdelta_enc((int)x - (int)xs[i - 1], &ev, &eb);
                        bw_put(&bw, ev, eb);
                    } else {
                        s1[i] = 0;
                        uint64_t mh = m8_c[id8] | m8_p[id8];
                        uint64_t mw = dilate8x8_nbr(m8_c, tx, ty, T8W, T8H) | dilate8x8_nbr(m8_p, tx, ty, T8W, T8H);
                        unsigned rc = 0;
                        t8_ns[n_ns] = (uint16_t)id8;
                        r8_ns[n_ns] = (uint16_t)rank64_wf(p8, mh, mw, wf_first, &rc);
                        rctx[n_ns] = (uint8_t)rc;
                        ++n_ns;
                    }
                    if (m8_c[id8] == 0) tc[ntc++] = (uint16_t)id8;
                    m8_c[id8] |= 1ULL << p8;
                }
                size_t exl = bw_finish(&bw);
                size_t cat = 0;
                cand[cat++] = (uint8_t)((ei << 2) | (wf_first << 1) | use_ro);
                if (use_ro) {
                    size_t l0 = encode_plane(pl, s1, m, 0); cat += put_blob(cand + cat, pl, l0);
                    cat += put_vu(cand + cat, n_sy);
                    if (n_sy) {
                        size_t ld = encode_plane(pl, dx_sy, n_sy, 0); cat += put_blob(cand + cat, pl, ld);
                        cat += put_blob(cand + cat, exbuf, exl);
                    }
                }
                size_t l1 = encode_plane(pl, t8_ns, n_ns, 0); cat += put_blob(cand + cat, pl, l1);
                size_t l2 = encode_ctx_rans(cr, r8_ns, rctx, n_ns, 8u, 64u); cat += put_blob(cand + cat, cr, l2);
                if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_CTX_T8_WF; }
            }
        }

        unsigned S64W = (W + 63u) / 64u, S64H = (H + 63u) / 64u;
        size_t N64 = (size_t)S64W * S64H;
        uint64_t *m64_c = calloc(N64, 8u), *m64_p = calloc(N64, 8u);
        uint16_t *t64c = malloc((size_t)m * 2u), *t64p = malloc((size_t)m * 2u);
        uint16_t *s64_ns = malloc((size_t)m * 2u), *rt8_ns = malloc((size_t)m * 2u);
        uint8_t *rt_ctx = malloc(m);
        for (int ei = 0; ei < 2; ++ei) {
            unsigned EP = (ei == 0 ? 2048u : 4096u);
            for (unsigned wf_first = 0; wf_first < 2u; ++wf_first) {
                memset(m8_c, 0, N8 * 8u); memset(m8_p, 0, N8 * 8u);
                memset(m64_c, 0, N64 * 8u); memset(m64_p, 0, N64 * 8u);
                unsigned ntc = 0, ntp = 0, n64c = 0, n64p = 0, n_sy = 0, n_ns = 0;
                BitW bw; bw_init(&bw, exbuf);
                for (unsigned i = 0; i < m; ++i) {
                    if (i > 0 && (i & (EP - 1u)) == 0) {
                        for (unsigned k = 0; k < ntp; ++k) m8_p[tp[k]] = 0;
                        uint64_t *tm = m8_p; m8_p = m8_c; m8_c = tm;
                        uint16_t *tt = tp; tp = tc; tc = tt;
                        ntp = ntc; ntc = 0;
                        for (unsigned k = 0; k < n64p; ++k) m64_p[t64p[k]] = 0;
                        tm = m64_p; m64_p = m64_c; m64_c = tm;
                        tt = t64p; t64p = t64c; t64c = tt;
                        n64p = n64c; n64c = 0;
                    }
                    unsigned x = xs[i], y = ys[i];
                    unsigned sx = x >> 6, sy64 = y >> 6; size_t id64 = (size_t)sy64 * S64W + sx;
                    unsigned t8loc = (((y >> 3) & 7u) << 3) | ((x >> 3) & 7u);
                    unsigned tx = x >> 3, ty = y >> 3; size_t id8 = (size_t)ty * T8W + tx;
                    unsigned p8 = ((y & 7u) << 3) | (x & 7u);
                    if (use_ro && i > 0 && y == ys[i - 1]) {
                        s1[i] = 1;
                        uint64_t ev = 0; unsigned eb = 0;
                        dx_sy[n_sy++] = (uint16_t)sdelta_enc((int)x - (int)xs[i - 1], &ev, &eb);
                        bw_put(&bw, ev, eb);
                    } else {
                        s1[i] = 0;
                        uint64_t mh64 = m64_c[id64] | m64_p[id64];
                        uint64_t mw64 = dilate8x8_nbr(m64_c, sx, sy64, S64W, S64H) | dilate8x8_nbr(m64_p, sx, sy64, S64W, S64H);
                        uint64_t mh8 = m8_c[id8] | m8_p[id8];
                        uint64_t mw8 = dilate8x8_nbr(m8_c, tx, ty, T8W, T8H) | dilate8x8_nbr(m8_p, tx, ty, T8W, T8H);
                        unsigned rc64 = 0, rc8 = 0;
                        s64_ns[n_ns] = (uint16_t)id64;
                        rt8_ns[n_ns] = (uint16_t)rank64_wf(t8loc, mh64, mw64, 0, &rc64);
                        rt_ctx[n_ns] = (uint8_t)rc64;
                        r8_ns[n_ns] = (uint16_t)rank64_wf(p8, mh8, mw8, wf_first, &rc8);
                        rctx[n_ns] = (uint8_t)rc8;
                        ++n_ns;
                    }
                    if (m64_c[id64] == 0) t64c[n64c++] = (uint16_t)id64;
                    m64_c[id64] |= 1ULL << t8loc;
                    if (m8_c[id8] == 0) tc[ntc++] = (uint16_t)id8;
                    m8_c[id8] |= 1ULL << p8;
                }
                size_t exl = bw_finish(&bw);
                size_t cat = 0;
                cand[cat++] = (uint8_t)((ei << 2) | (wf_first << 1) | use_ro);
                if (use_ro) {
                    size_t l0 = encode_plane(pl, s1, m, 0); cat += put_blob(cand + cat, pl, l0);
                    cat += put_vu(cand + cat, n_sy);
                    if (n_sy) {
                        size_t ld = encode_plane(pl, dx_sy, n_sy, 0); cat += put_blob(cand + cat, pl, ld);
                        cat += put_blob(cand + cat, exbuf, exl);
                    }
                }
                unsigned nsb = (n_ns + 4095u) / 4096u;
                size_t ls_single = encode_plane(pl, s64_ns, n_ns, 0);
                uint8_t *sub_buf = malloc((size_t)n_ns * 2u + 32768u);
                size_t ls_sub = (size_t)-1;
                if (nsb > 1u && N64 <= 256u) {
                    ls_sub = 0;
                    sub_buf[ls_sub++] = (uint8_t)nsb;
                    for (unsigned sb = 0; sb < nsb; ++sb) {
                        unsigned i0 = sb * 4096u, i1 = i0 + 4096u < n_ns ? i0 + 4096u : n_ns;
                        uint8_t *tmp = malloc((size_t)(i1 - i0) * 2u + 8192u);
                        size_t tl = encode_plane(tmp, s64_ns + i0, i1 - i0, 0);
                        ls_sub += put_blob(sub_buf + ls_sub, tmp, tl);
                        free(tmp);
                    }
                }
                if (ls_sub < ls_single) { cand[cat++] = 1; memcpy(cand + cat, sub_buf, ls_sub); cat += ls_sub; }
                else { cand[cat++] = 0; cat += put_blob(cand + cat, pl, ls_single); }
                size_t l1 = encode_ctx_rans(cr, rt8_ns, rt_ctx, n_ns, 8u, 64u); cat += put_blob(cand + cat, cr, l1);
                size_t l2 = encode_ctx_rans(cr, r8_ns, rctx, n_ns, 8u, 64u); cat += put_blob(cand + cat, cr, l2);
                if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_CTX_S64_WF; }
                free(sub_buf);
            }
        }
        free(m64_c); free(m64_p); free(t64c); free(t64p); free(s64_ns); free(rt8_ns); free(rt_ctx);
        free(m8_c); free(m8_p); free(tc); free(tp); free(rctx); free(t8_ns); free(r8_ns); free(dx_sy); free(cr);
    }

    memcpy(out, best_b, best_len);
    free(xs); free(ys); free(s1); free(s2); free(s3); free(exbuf); free(pl); free(cand); free(best_b);
    return best_len;
}

static int decode_spatial_section(const uint8_t *in, size_t len, uint8_t mode, uint32_t W, uint32_t H, unsigned m, DecWS *ws) {
    const uint8_t *p = in, *end = in + len;

    if (mode == SP_XY) {
        const uint8_t *p1, *p2; size_t l1, l2;
        if (!get_blob(&p, end, &p1, &l1) || !get_blob(&p, end, &p2, &l2) || p != end) return 0;
        PlaneDec *Q[2]; unsigned nq = 0;
        int r1 = plane_begin(p1, l1, ws->x_a, m, &ws->P[0], ws->tmp_b8);
        int r2 = plane_begin(p2, l2, ws->y_a, m, &ws->P[1], ws->tmp_b8);
        if (!r1 || !r2) return 0;
        if (r1 == 2) Q[nq++] = &ws->P[0];
        if (r2 == 2) Q[nq++] = &ws->P[1];
        return ans_run_multi(Q, nq, m);
    }
    if (mode == SP_DXY) {
        const uint8_t *p1, *p2; size_t l1, l2;
        if (!get_blob(&p, end, &p1, &l1) || !get_blob(&p, end, &p2, &l2) || p != end) return 0;
        PlaneDec *Q[2]; unsigned nq = 0;
        int r1 = plane_begin(p1, l1, ws->s1, m, &ws->P[0], ws->tmp_b8);
        int r2 = plane_begin(p2, l2, ws->s2, m, &ws->P[1], ws->tmp_b8);
        if (!r1 || !r2) return 0;
        if (r1 == 2) Q[nq++] = &ws->P[0];
        if (r2 == 2) Q[nq++] = &ws->P[1];
        if (!ans_run_multi(Q, nq, m)) return 0;
        uint16_t x = 0, y = 0;
        for (unsigned i = 0; i < m; ++i) {
            x = (uint16_t)((int)x + unzz16(ws->s1[i]));
            y = (uint16_t)((int)y + unzz16(ws->s2[i]));
            ws->x_a[i] = x; ws->y_a[i] = y;
        }
        return 1;
    }
    if (mode == SP_TILE_SUB) {
        if (p >= end) return 0;
        unsigned cfg = *p++;
        unsigned use_mtf = cfg >> 7, sh = (cfg >> 4) & 7u, nsb = cfg & 15u;
        if (sh < 1u || sh > 3u || nsb < 1u || nsb > 16u) return 0;
        unsigned step = 1u << sh;
        unsigned tw = (W + step - 1u) >> sh, th = (H + step - 1u) >> sh;
        unsigned pw = pow2_bits(tw);
        size_t nt = (size_t)th << pw;
        if (nt > 65535u) return 0;
        const uint8_t *pl_loc; size_t l_loc;
        if (!get_blob(&p, end, &pl_loc, &l_loc)) return 0;
        if (nsb == 1u) {
            const uint8_t *pl_t; size_t l_t;
            if (!get_blob(&p, end, &pl_t, &l_t) || p != end) return 0;
            PlaneDec *Q[2]; unsigned nq = 0;
            int r1 = plane_begin(pl_t, l_t, ws->s1, m, &ws->P[0], ws->tmp_b8);
            int r2 = plane_begin(pl_loc, l_loc, ws->s2, m, &ws->P[1], ws->tmp_b8);
            if (!r1 || !r2) return 0;
            if (r1 == 2) Q[nq++] = &ws->P[0];
            if (r2 == 2) Q[nq++] = &ws->P[1];
            if (!ans_run_multi(Q, nq, m)) return 0;
        } else {
            int rl = plane_begin(pl_loc, l_loc, ws->s2, m, &ws->P[1], ws->tmp_b8);
            if (!rl) return 0;
            if (rl == 2) ans_init_state(&ws->P[1]);
            unsigned sb_len = (m + nsb - 1u) / nsb;
            for (unsigned b = 0; b < nsb; ++b) {
                unsigned i0 = b * sb_len, i1 = i0 + sb_len < m ? i0 + sb_len : m, cnt = i1 - i0;
                const uint8_t *pl_t; size_t l_t;
                if (!get_blob(&p, end, &pl_t, &l_t)) return 0;
                int rt = plane_begin(pl_t, l_t, ws->s1 + i0, cnt, &ws->P[0], ws->tmp_b8);
                if (!rt) return 0;
                PlaneDec *Q[2]; unsigned nq = 0;
                if (rt == 2) { ans_init_state(&ws->P[0]); Q[nq++] = &ws->P[0]; }
                if (rl == 2) Q[nq++] = &ws->P[1];
                if (nq && !ans_step_multi(Q, nq, cnt)) return 0;
                if (rt == 2 && !ans_finish_one(&ws->P[0], cnt)) return 0;
            }
            if (p != end) return 0;
            if (rl == 2 && !ans_finish_one(&ws->P[1], m)) return 0;
        }
        if (use_mtf && !apply_mtf8_decode(ws->s1, ws->s2, m, 1u << (2u * sh), nt, ws->mru)) return 0;
        return unpack_tile_pow2(ws->s1, ws->s2, m, sh, pw, W, H, ws->x_a, ws->y_a);
    }
    if (mode == SP_ROW_LASTX) {
        if (p >= end || H > 2048u) return 0;
        unsigned cfg = *p++;
        unsigned use_dt0 = cfg & 1u, split_dx = (cfg >> 1) & 1u;
        const uint8_t *py; size_t ly;
        if (!get_blob(&p, end, &py, &ly)) return 0;
        uint16_t last_x[2048] = {0};
        if (!split_dx) {
            const uint8_t *px; size_t lx;
            if (!get_blob(&p, end, &px, &lx) || p != end) return 0;
            PlaneDec *Q[2]; unsigned nq = 0;
            int r1 = plane_begin(py, ly, ws->s1, m, &ws->P[0], ws->tmp_b8);
            int r2 = plane_begin(px, lx, ws->s2, m, &ws->P[1], ws->tmp_b8);
            if (!r1 || !r2) return 0;
            if (r1 == 2) Q[nq++] = &ws->P[0];
            if (r2 == 2) Q[nq++] = &ws->P[1];
            if (!ans_run_multi(Q, nq, m)) return 0;
            uint16_t prev_y = 0;
            if (use_dt0) {
                uint64_t pt = ws->t_a[0];
                for (unsigned i = 0; i < m; ++i) {
                    uint64_t t = ws->t_a[i];
                    unsigned base_y = (i > 0 && t == pt) ? prev_y : 0u;
                    uint16_t y = (uint16_t)((int)base_y + (int)unzz16(ws->s1[i]));
                    if (y >= H) return 0;
                    uint16_t x = (uint16_t)((int)last_x[y] + (int)unzz16(ws->s2[i]));
                    last_x[y] = x; prev_y = y; pt = t;
                    ws->x_a[i] = x; ws->y_a[i] = y;
                }
            } else {
                for (unsigned i = 0; i < m; ++i) {
                    uint16_t y = (uint16_t)((int)prev_y + (int)unzz16(ws->s1[i]));
                    if (y >= H) return 0;
                    uint16_t x = (uint16_t)((int)last_x[y] + (int)unzz16(ws->s2[i]));
                    last_x[y] = x; prev_y = y;
                    ws->x_a[i] = x; ws->y_a[i] = y;
                }
            }
            return 1;
        }
        uint32_t n_sy = 0;
        if (!get_vu(&p, end, &n_sy) || n_sy > m) return 0;
        unsigned n_ns = m - n_sy;
        const uint8_t *px1, *px2; size_t lx1, lx2;
        if (!get_blob(&p, end, &px1, &lx1) || !get_blob(&p, end, &px2, &lx2) || p != end) return 0;
        if (!decode_plane(py, ly, ws->s1, m, &ws->P[0], ws->tmp_b8)) return 0;
        if (!decode_plane(px1, lx1, ws->s2, n_sy, &ws->P[0], ws->tmp_b8)) return 0;
        if (!decode_plane(px2, lx2, ws->s3, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
        ws->s2[n_sy] = 0; ws->s3[n_ns] = 0;
        uint16_t prev_y = 0;
        unsigned isy = 0, ins = 0;
        if (use_dt0) {
            uint64_t pt = ws->t_a[0];
            for (unsigned i = 0; i < m; ++i) {
                uint64_t t = ws->t_a[i];
                unsigned base_y = (i > 0 && t == pt) ? prev_y : 0u;
                uint16_t y = (uint16_t)((int)base_y + (int)unzz16(ws->s1[i]));
                if (y >= H) return 0;
                unsigned f = (i > 0) & (y == prev_y);
                uint16_t zdx = f ? ws->s2[isy] : ws->s3[ins];
                isy += f; ins += (f ^ 1u);
                uint16_t x = (uint16_t)((int)last_x[y] + (int)unzz16(zdx));
                last_x[y] = x; prev_y = y; pt = t;
                ws->x_a[i] = x; ws->y_a[i] = y;
            }
        } else {
            for (unsigned i = 0; i < m; ++i) {
                uint16_t y = (uint16_t)((int)prev_y + (int)unzz16(ws->s1[i]));
                if (y >= H) return 0;
                unsigned f = (i > 0) & (y == prev_y);
                uint16_t zdx = f ? ws->s2[isy] : ws->s3[ins];
                isy += f; ins += (f ^ 1u);
                uint16_t x = (uint16_t)((int)last_x[y] + (int)unzz16(zdx));
                last_x[y] = x; prev_y = y;
                ws->x_a[i] = x; ws->y_a[i] = y;
            }
        }
        return isy == n_sy && ins == n_ns;
    }
    if (mode == SP_ROWBAND8 || mode == SP_ROWBAND16) {
        if (p >= end) return 0;
        unsigned NB = (mode == SP_ROWBAND8) ? 8u : 16u;
        const uint8_t *yb_lut = (NB == 8u) ? ws->lut_b8 : ws->lut_b16;
        unsigned use_dy = *p++;
        const uint8_t *psy; size_t lsy;
        if (!get_blob(&p, end, &psy, &lsy)) return 0;
        if (!decode_bit_plane_u8(psy, lsy, ws->u8_a, m, &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
        uint32_t n_sy;
        if (!get_vu(&p, end, &n_sy) || n_sy > m) return 0;
        unsigned n_ns = m - n_sy;
        if (n_sy) {
            const uint8_t *pdx; size_t ldx;
            if (!get_blob(&p, end, &pdx, &ldx)) return 0;
            if (!decode_plane(pdx, ldx, ws->s2, n_sy, &ws->P[0], ws->tmp_b8)) return 0;
        }
        ws->s2[n_sy] = 0;
        const uint8_t *py; size_t ly;
        if (!get_blob(&p, end, &py, &ly)) return 0;
        if (!decode_plane(py, ly, ws->s3, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
        if (use_dy) {
            uint16_t y = 0;
            for (unsigned i = 0; i < n_ns; ++i) { y = (uint16_t)((int)y + (int)unzz16(ws->s3[i])); ws->s3[i] = y; }
        }
        ws->s3[n_ns] = 0;
        unsigned bcnt[16] = {0}, boff[16] = {0}, acc = 0;
        for (unsigned b = 0; b < NB; ++b) {
            if (!get_vu(&p, end, &bcnt[b]) || bcnt[b] > n_ns - acc) return 0;
            boff[b] = acc;
            if (bcnt[b]) {
                const uint8_t *px; size_t lx;
                if (!get_blob(&p, end, &px, &lx)) return 0;
                if (!decode_plane(px, lx, ws->s4 + acc, bcnt[b], &ws->P[0], ws->tmp_b8)) return 0;
            }
            acc += bcnt[b];
        }
        if (acc != n_ns || p != end) return 0;
        ws->s4[n_ns] = 0;
        unsigned max_y = 0;
        for (unsigned i = 0; i < n_ns; ++i) if (ws->s3[i] > max_y) max_y = ws->s3[i];
        if (max_y >= H) return 0;
        unsigned bcur[16]; memcpy(bcur, boff, sizeof(bcur));
        unsigned isy = 0, ins = 0;
        uint16_t prev_x = 0, prev_y = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned f = ws->u8_a[i];
            uint16_t ny = ws->s3[ins];
            unsigned b = yb_lut[ny];
            uint16_t nx = ws->s4[bcur[b]];
            prev_x = f ? (uint16_t)((int)prev_x + (int)unzz16(ws->s2[isy])) : nx;
            prev_y = f ? prev_y : ny;
            isy += f;
            ins += (f ^ 1u);
            bcur[b] += (f ^ 1u);
            ws->x_a[i] = prev_x; ws->y_a[i] = prev_y;
        }
        return isy == n_sy && ins == n_ns;
    }
    if (mode == SP_ROW_WF64) {
        if (p >= end || H > 1024u || W > 2048u) return 0;
        unsigned cfg = *p++;
        unsigned sy_mode = cfg & 1u, y_mode = (cfg >> 1) & 7u, x_mode = (cfg >> 4) & 7u;
        uint32_t n_ns = 0;
        if (!get_vu(&p, end, &n_ns) || n_ns == 0u || n_ns > m) return 0;
        if (sy_mode == 0u) {
            uint8_t qmap[4];
            uint8_t *eb[8] = { ws->u8_a, ws->u8_b, ws->u8_c, ws->u8_d, ws->u8_e, ws->u8_f, ws->u8_g, ws->u8_h };
            uint32_t cnt[8], pos[8] = {0};
            if (!decode_bin_q8(&p, end, m, 4u, qmap, eb, cnt, ws)) return 0;
            unsigned prev_sy = 0u, got_ns = 0u;
            uint8_t *sy_out = (uint8_t *)ws->s6;
            for (unsigned i = 0; i < m; ++i) {
                unsigned dt0 = (i > 0 && ws->t_a[i] == ws->t_a[i - 1u]);
                unsigned c0 = (dt0 << 1) | prev_sy;
                unsigned qm = qmap[c0], b = qm & 7u;
                if (pos[b] >= cnt[b]) return 0;
                unsigned sy = (qm >> 3) ^ eb[b][pos[b]++];
                sy_out[i] = (uint8_t)sy;
                got_ns += (sy ^ 1u);
                prev_sy = sy;
            }
            for (unsigned b = 0; b < 8u; ++b) if (pos[b] != cnt[b]) return 0;
            if (got_ns != n_ns || sy_out[0] != 0u) return 0;
        } else {
            const uint8_t *pr, *rex; size_t lr, lrex;
            if (!get_blob(&p, end, &pr, &lr) || !decode_plane(pr, lr, ws->s1, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
            if (!get_blob(&p, end, &rex, &lrex)) return 0;
            BitR br; br_init(&br, rex, lrex);
            uint8_t *sy_out = (uint8_t *)ws->s6;
            unsigned out_i = 0;
            for (unsigned j = 0; j < n_ns; ++j) {
                if (out_i >= m) return 0;
                sy_out[out_i++] = 0u;
                uint64_t r64 = dt_fine_dec(ws->s1[j], &br);
                if (r64 > (uint64_t)(m - out_i)) return 0;
                unsigned r = (unsigned)r64;
                for (unsigned k = 0; k < r; ++k) sy_out[out_i++] = 1u;
            }
            if (out_i != m) return 0;
        }

        const uint8_t *sy_arr = (const uint8_t *)ws->s6;
        if (y_mode <= 1u) {
            uint32_t cnt[6], off[6], pos[6];
            if (!decode_ctx_planes(&p, end, n_ns, 6u, ws->s2, cnt, off, ws)) return 0;
            memcpy(pos, off, sizeof(pos));
            uint64_t rh0[16]={0}, rh1[16]={0}, rw0[16]={0}, rw1[16]={0}, rl0[16]={0}, rl1[16]={0};
            uint16_t next_y[1024]; memset(next_y, 0xff, sizeof(next_y));
            unsigned NWy = (H + 63u) >> 6;
            uint16_t py = 0; unsigned prev_dys = 2u;
            for (unsigned i = 0; i < m; ++i) {
                if (i > 0 && (i & 255u) == 0u) { memcpy(rh1, rh0, sizeof(rh0)); memset(rh0, 0, sizeof(rh0)); }
                if (i > 0 && (i & 2047u) == 0u) { memcpy(rw1, rw0, sizeof(rw0)); memset(rw0, 0, sizeof(rw0)); }
                if (i > 0 && (i & 16383u) == 0u) { memcpy(rl1, rl0, sizeof(rl0)); memset(rl0, 0, sizeof(rl0)); }
                unsigned y;
                if (sy_arr[i]) {
                    y = py;
                } else {
                    unsigned c0;
                    if (y_mode == 0u) {
                        unsigned dt0 = (i > 0 && ws->t_a[i] == ws->t_a[i - 1u]);
                        c0 = dt0 * 3u + rows_ctx_only(H, rh0, rh1);
                    } else {
                        unsigned pop = 0;
                        for (unsigned w = 0; w < NWy; ++w) pop += (unsigned)__builtin_popcountll(rh0[w] | rh1[w]);
                        c0 = prev_dys * 2u + (pop > 32u);
                    }
                    if (pos[c0] >= off[c0] + cnt[c0]) return 0;
                    unsigned sym = ws->s2[pos[c0]++];
                    if (sym == 0u) {
                        if (i == 0 || next_y[py] >= H) return 0;
                        y = next_y[py];
                    } else if (sym <= 8u) {
                        int dy = (sym <= 4u) ? ((int)sym - 5) : ((int)sym - 4);
                        int yi = (int)py + dy;
                        if (i == 0 || yi < 0 || yi >= (int)H) return 0;
                        y = (uint16_t)yi;
                    } else {
                        uint64_t b0[16], b1[16], b2[16], b3[16];
                        unsigned p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                        rows_build_s(H, rh0, rh1, rw0, rw1, rl0, rl1, b0, b1, b2, b3, &p0, &p1, &p2, &p3);
                        if (!unrank_rows_s(sym - 9u, H, b0, b1, b2, b3, p0, p1, p2, p3, &y)) return 0;
                    }
                    int dy = (i > 0) ? ((int)y - (int)py) : 9999;
                    prev_dys = (dy == -1) ? 0u : (dy == 1 ? 1u : 2u);
                    if (i > 0) next_y[py] = (uint16_t)y;
                }
                uint64_t yb = 1ULL << (y & 63u);
                rh0[y >> 6] |= yb; rw0[y >> 6] |= yb; rl0[y >> 6] |= yb;
                ws->y_a[i] = (uint16_t)y;
                py = (uint16_t)y;
            }
            for (unsigned c0 = 0; c0 < 6u; ++c0) if (pos[c0] != off[c0] + cnt[c0]) return 0;
        } else if (y_mode == 2u) {
            uint32_t cnt[8], off[8], pos[8];
            if (!decode_ctx_planes(&p, end, n_ns, 8u, ws->s2, cnt, off, ws)) return 0;
            memcpy(pos, off, sizeof(pos));
            uint16_t py = 0; int pdy = 0;
            for (unsigned i = 0; i < m; ++i) {
                unsigned y;
                if (sy_arr[i]) {
                    y = py;
                } else {
                    unsigned c0 = (((unsigned)(pdy < 0)) << 2) | (py & 3u);
                    if (pos[c0] >= off[c0] + cnt[c0]) return 0;
                    unsigned sym = ws->s2[pos[c0]++];
                    if (sym >= H) return 0;
                    y = py + sym; if (y >= H) y -= H;
                    pdy = (i > 0) ? ((int)y - (int)py) : 0;
                }
                ws->y_a[i] = (uint16_t)y;
                py = (uint16_t)y;
            }
            for (unsigned c0 = 0; c0 < 8u; ++c0) if (pos[c0] != off[c0] + cnt[c0]) return 0;
        } else if (y_mode <= 4u) {
            unsigned use_xor = (y_mode == 4u);
            uint32_t cnt[24], off[24], pos[24];
            if (!decode_ctx_planes(&p, end, n_ns, 24u, ws->s2, cnt, off, ws)) return 0;
            memcpy(pos, off, sizeof(pos));
            uint16_t py = 0; unsigned pd6 = 5u;
            for (unsigned i = 0; i < m; ++i) {
                unsigned y;
                if (sy_arr[i]) {
                    y = py;
                } else {
                    unsigned c0 = pd6 * 4u + (py & 3u);
                    if (pos[c0] >= off[c0] + cnt[c0]) return 0;
                    unsigned sym = ws->s2[pos[c0]++];
                    if (use_xor) {
                        y = py ^ sym;
                    } else {
                        if (sym >= H) return 0;
                        y = py + sym; if (y >= H) y -= H;
                    }
                    if (y >= H) return 0;
                    int dy = (i > 0) ? ((int)y - (int)py) : 0;
                    pd6 = (dy == 1) ? 0u : (dy == -1 ? 1u : (dy >= 2 && dy <= 8 ? 2u : (dy <= -2 && dy >= -8 ? 3u : (dy > 0 ? 4u : 5u))));
                }
                ws->y_a[i] = (uint16_t)y;
                py = (uint16_t)y;
            }
            for (unsigned c0 = 0; c0 < 24u; ++c0) if (pos[c0] != off[c0] + cnt[c0]) return 0;
        } else return 0;

        unsigned NW = (W + 63u) >> 6;
        size_t gsz = (size_t)H * NW;
        uint32_t s_allow = (NW == 32u) ? 0xffffffffu : ((1u << NW) - 1u);
        if (x_mode <= 3u) {
            unsigned xor1 = x_mode & 1u, wf_first = (x_mode >> 1) & 1u;
            uint8_t qmap[16];
            uint8_t *eb[8] = { ws->u8_a, ws->u8_b, ws->u8_c, ws->u8_d, ws->u8_e, ws->u8_f, ws->u8_g, ws->u8_h };
            uint32_t hcnt[8], hpos[8] = {0};
            if (!decode_bin_q8(&p, end, m, 16u, qmap, eb, hcnt, ws)) return 0;
            uint32_t n_dx = 0;
            if (!get_vu(&p, end, &n_dx) || n_dx > m) return 0;
            uint32_t n_wf = m - n_dx;
            uint32_t dcnt[4] = {0}, doff[4] = {0}, dpos[4] = {0};
            uint32_t scnt[3] = {0}, soff[3] = {0}, spos[3] = {0};
            uint32_t bcnt[4] = {0}, boff[4] = {0}, bpos[4] = {0};
            if (n_dx && !decode_ctx_planes(&p, end, n_dx, 4u, ws->s2, dcnt, doff, ws)) return 0;
            if (n_wf) {
                if (!decode_ctx_planes(&p, end, n_wf, 3u, ws->s3, scnt, soff, ws)) return 0;
                if (!decode_ctx_planes(&p, end, n_wf, 4u, ws->s4, bcnt, boff, ws)) return 0;
            }
            if (p != end) return 0;
            memcpy(dpos, doff, sizeof(dpos));
            memcpy(spos, soff, sizeof(spos));
            memcpy(bpos, boff, sizeof(bpos));
            uint64_t *gh0 = ws->wf_buf, *gh1 = gh0 + gsz, *gw0 = gh1 + gsz, *gw1 = gw0 + gsz, *gl0 = gw1 + gsz, *gl1 = gl0 + gsz;
            uint32_t *th0 = ws->wf_th0, *th1 = ws->wf_th1, *tw0 = ws->wf_tw0, *tw1 = ws->wf_tw1, *tl0 = ws->wf_tl0, *tl1 = ws->wf_tl1;
            unsigned nth0 = 0, nth1 = 0, ntw0 = 0, ntw1 = 0, ntl0 = 0, ntl1 = 0;
            uint32_t sh0[1024]={0}, sh1[1024]={0}, sw0[1024]={0}, sw1[1024]={0}, sl0[1024]={0}, sl1[1024]={0};
            int32_t row_lx[1024]; for (unsigned yy = 0; yy < H; ++yy) row_lx[yy] = -1;
            uint16_t px = 0, py = 0; unsigned pdx1 = 0u;
            int ok_x = 1;
            for (unsigned i = 0; i < m; ++i) {
                if (i > 0 && (i & 511u) == 0u) {
                    for (unsigned k = 0; k < nth1; ++k) gh1[th1[k]] = 0ULL;
                    uint64_t *t = gh1; gh1 = gh0; gh0 = t;
                    uint32_t *tt = th1; th1 = th0; th0 = tt;
                    nth1 = nth0; nth0 = 0u;
                    memcpy(sh1, sh0, H * 4u); memset(sh0, 0, H * 4u);
                }
                if (i > 0 && (i & 4095u) == 0u) {
                    for (unsigned k = 0; k < ntw1; ++k) gw1[tw1[k]] = 0ULL;
                    uint64_t *t = gw1; gw1 = gw0; gw0 = t;
                    uint32_t *tt = tw1; tw1 = tw0; tw0 = tt;
                    ntw1 = ntw0; ntw0 = 0u;
                    memcpy(sw1, sw0, H * 4u); memset(sw0, 0, H * 4u);
                }
                if (i > 0 && (i & 32767u) == 0u) {
                    for (unsigned k = 0; k < ntl1; ++k) gl1[tl1[k]] = 0ULL;
                    uint64_t *t = gl1; gl1 = gl0; gl0 = t;
                    uint32_t *tt = tl1; tl1 = tl0; tl0 = tt;
                    ntl1 = ntl0; ntl0 = 0u;
                    memcpy(sl1, sl0, H * 4u); memset(sl0, 0, H * 4u);
                }
                unsigned y = ws->y_a[i];
                unsigned sy = (i > 0 && y == py);
                unsigned dt0 = (i > 0 && ws->t_a[i] == ws->t_a[i - 1u]);
                int32_t rlx = row_lx[y];
                unsigned hc = (pdx1 << 3) | (sy << 2) | (dt0 << 1) | (rlx >= 0);
                unsigned qm = qmap[hc], hb = qm & 7u;
                if (hpos[hb] >= hcnt[hb]) { ok_x = 0; break; }
                unsigned use_dx = (qm >> 3) ^ eb[hb][hpos[hb]++];
                unsigned x; int dx_prev = 0;
                if (use_dx) {
                    unsigned dc = (sy << 1) | dt0;
                    if (dpos[dc] >= doff[dc] + dcnt[dc]) { ok_x = 0; break; }
                    dx_prev = (int)ws->s2[dpos[dc]++] - 8;
                    int xi = ((sy || rlx < 0) ? (int)px : (int)rlx) + dx_prev;
                    if (xi < 0 || xi >= (int)W) { ok_x = 0; break; }
                    x = (unsigned)xi;
                } else {
                    uint32_t s_cur = sh0[y] | sh1[y];
                    uint32_t s_h = s_cur | (y > 0 ? (sh0[y - 1u] | sh1[y - 1u]) : 0u) | (y + 1u < H ? (sh0[y + 1u] | sh1[y + 1u]) : 0u);
                    uint32_t s_w = (sw0[y] | sw1[y]) | (y > 0 ? (sw0[y - 1u] | sw1[y - 1u]) : 0u) | (y + 1u < H ? (sw0[y + 1u] | sw1[y + 1u]) : 0u);
                    uint32_t s_l = (sl0[y] | sl1[y]) | (y > 0 ? (sl0[y - 1u] | sl1[y - 1u]) : 0u) | (y + 1u < H ? (sl0[y + 1u] | sl1[y + 1u]) : 0u);
                    uint64_t sb0, sb1, sb2, sb3, sb4; unsigned sp0, sp1, sp2, sp3, sp4;
                    unsigned sc = ctx64_5t(s_cur, s_h, sw0[y] | sw1[y], s_w, s_l, s_allow, &sb0, &sb1, &sb2, &sb3, &sb4, &sp0, &sp1, &sp2, &sp3, &sp4);
                    if (sc > 2u) sc = 2u;
                    if (spos[sc] >= soff[sc] + scnt[sc]) { ok_x = 0; break; }
                    unsigned s = 0;
                    if (!unrank64_5t(ws->s3[spos[sc]++], sb0, sb1, sb2, sb3, sb4, s_allow, sp0, sp1, sp2, sp3, sp4, &s) || s >= NW) { ok_x = 0; break; }
                    uint64_t allow = (s + 1u == NW && (W & 63u)) ? ((1ULL << (W & 63u)) - 1ULL) : ~0ULL;
                    uint64_t mh = gh0[(size_t)y * NW + s] | gh1[(size_t)y * NW + s];
                    uint64_t wh = wf_dilate3(gh0, gh1, y, s, NW, H);
                    uint64_t mw = gw0[(size_t)y * NW + s] | gw1[(size_t)y * NW + s];
                    uint64_t ww = wf_dilate3(gw0, gw1, y, s, NW, H);
                    uint64_t ml = gl0[(size_t)y * NW + s] | gl1[(size_t)y * NW + s];
                    uint64_t w5 = ww | (ww << 1) | (ww >> 1);
                    uint64_t bb0, bb1, bb2, bb3, bb4; unsigned bp0, bp1, bp2, bp3, bp4;
                    uint64_t i0 = wf_first ? (wh & ~mh) : mh;
                    uint64_t i1 = wf_first ? mh : (wh & ~mh);
                    unsigned bc = ctx64_5t(i0, i1, mw | ww, w5, ml, allow, &bb0, &bb1, &bb2, &bb3, &bb4, &bp0, &bp1, &bp2, &bp3, &bp4);
                    if (bpos[bc] >= boff[bc] + bcnt[bc]) { ok_x = 0; break; }
                    unsigned bit = 0;
                    if (!unrank64_5t(ws->s4[bpos[bc]++], bb0, bb1, bb2, bb3, bb4, allow, bp0, bp1, bp2, bp3, bp4, &bit)) { ok_x = 0; break; }
                    x = (s << 6) | bit;
                }
                pdx1 = (use_dx && (dx_prev == 1 || dx_prev == 0));
                unsigned s = x >> 6, bit = x & 63u;
                uint64_t bm = 1ULL << bit;
                uint32_t idx = (uint32_t)((size_t)y * NW + s);
                th0[nth0] = idx; nth0 += (gh0[idx] == 0ULL); gh0[idx] |= bm;
                tw0[ntw0] = idx; ntw0 += (gw0[idx] == 0ULL); gw0[idx] |= bm;
                tl0[ntl0] = idx; ntl0 += (gl0[idx] == 0ULL); gl0[idx] |= bm;
                sh0[y] |= 1u << s; sw0[y] |= 1u << s; sl0[y] |= 1u << s;
                row_lx[y] = (int32_t)x;
                px = (uint16_t)x; py = (uint16_t)y;
                unsigned rx = x ^ xor1;
                if (rx >= W) { ok_x = 0; break; }
                ws->x_a[i] = (uint16_t)rx;
            }
            for (unsigned k = 0; k < nth0; ++k) gh0[th0[k]] = 0ULL;
            for (unsigned k = 0; k < nth1; ++k) gh1[th1[k]] = 0ULL;
            for (unsigned k = 0; k < ntw0; ++k) gw0[tw0[k]] = 0ULL;
            for (unsigned k = 0; k < ntw1; ++k) gw1[tw1[k]] = 0ULL;
            for (unsigned k = 0; k < ntl0; ++k) gl0[tl0[k]] = 0ULL;
            for (unsigned k = 0; k < ntl1; ++k) gl1[tl1[k]] = 0ULL;
            if (!ok_x) return 0;
            for (unsigned b = 0; b < 8u; ++b) if (hpos[b] != hcnt[b]) return 0;
            for (unsigned c0 = 0; c0 < 4u; ++c0) if (dpos[c0] != doff[c0] + dcnt[c0]) return 0;
            for (unsigned c0 = 0; c0 < 3u; ++c0) if (spos[c0] != soff[c0] + scnt[c0]) return 0;
            for (unsigned c0 = 0; c0 < 4u; ++c0) if (bpos[c0] != boff[c0] + bcnt[c0]) return 0;
            return 1;
        }
        if (x_mode == 4u) {
            uint32_t mcnt[4], moff[4], mpos[4];
            if (!decode_ctx_planes(&p, end, m, 4u, ws->s2, mcnt, moff, ws)) return 0;
            uint32_t n_wf = 0;
            if (!get_vu(&p, end, &n_wf) || n_wf > m) return 0;
            uint32_t scnt[3] = {0}, soff[3] = {0}, spos[3] = {0};
            uint32_t bcnt[4] = {0}, boff[4] = {0}, bpos[4] = {0};
            if (n_wf) {
                if (!decode_ctx_planes(&p, end, n_wf, 3u, ws->s3, scnt, soff, ws)) return 0;
                if (!decode_ctx_planes(&p, end, n_wf, 4u, ws->s4, bcnt, boff, ws)) return 0;
            }
            if (p != end) return 0;
            memcpy(mpos, moff, sizeof(mpos));
            memcpy(spos, soff, sizeof(spos));
            memcpy(bpos, boff, sizeof(bpos));
            uint64_t *gh0 = ws->wf_buf, *gh1 = gh0 + gsz, *gw0 = gh1 + gsz, *gw1 = gw0 + gsz, *gl0 = gw1 + gsz, *gl1 = gl0 + gsz;
            uint32_t *th0 = ws->wf_th0, *th1 = ws->wf_th1, *tw0 = ws->wf_tw0, *tw1 = ws->wf_tw1, *tl0 = ws->wf_tl0, *tl1 = ws->wf_tl1;
            unsigned nth0 = 0, nth1 = 0, ntw0 = 0, ntw1 = 0, ntl0 = 0, ntl1 = 0;
            uint32_t sh0[1024]={0}, sh1[1024]={0}, sw0[1024]={0}, sw1[1024]={0}, sl0[1024]={0}, sl1[1024]={0};
            uint16_t r8[1024][8];
            for (unsigned yy = 0; yy < H; ++yy) for (int k = 0; k < 8; ++k) r8[yy][k] = 0xffffu;
            uint16_t py = 0;
            int ok_x = 1;
            for (unsigned i = 0; i < m; ++i) {
                if (i > 0 && (i & 511u) == 0u) {
                    for (unsigned k = 0; k < nth1; ++k) gh1[th1[k]] = 0ULL;
                    uint64_t *t = gh1; gh1 = gh0; gh0 = t;
                    uint32_t *tt = th1; th1 = th0; th0 = tt;
                    nth1 = nth0; nth0 = 0u;
                    memcpy(sh1, sh0, H * 4u); memset(sh0, 0, H * 4u);
                }
                if (i > 0 && (i & 4095u) == 0u) {
                    for (unsigned k = 0; k < ntw1; ++k) gw1[tw1[k]] = 0ULL;
                    uint64_t *t = gw1; gw1 = gw0; gw0 = t;
                    uint32_t *tt = tw1; tw1 = tw0; tw0 = tt;
                    ntw1 = ntw0; ntw0 = 0u;
                    memcpy(sw1, sw0, H * 4u); memset(sw0, 0, H * 4u);
                }
                if (i > 0 && (i & 32767u) == 0u) {
                    for (unsigned k = 0; k < ntl1; ++k) gl1[tl1[k]] = 0ULL;
                    uint64_t *t = gl1; gl1 = gl0; gl0 = t;
                    uint32_t *tt = tl1; tl1 = tl0; tl0 = tt;
                    ntl1 = ntl0; ntl0 = 0u;
                    memcpy(sl1, sl0, H * 4u); memset(sl0, 0, H * 4u);
                }
                unsigned y = ws->y_a[i];
                unsigned sy = (i > 0 && y == py);
                unsigned dt0 = (i > 0 && ws->t_a[i] == ws->t_a[i - 1u]);
                unsigned mc = (sy << 1) | dt0;
                if (mpos[mc] >= moff[mc] + mcnt[mc]) { ok_x = 0; break; }
                unsigned sym = ws->s2[mpos[mc]++];
                unsigned x;
                if (sym < 8u) {
                    x = r8[y][sym];
                    if (x >= W) { ok_x = 0; break; }
                    for (unsigned k = sym; k > 0u; --k) r8[y][k] = r8[y][k - 1u];
                    r8[y][0] = (uint16_t)x;
                } else if (sym == 8u) {
                    uint32_t s_cur = sh0[y] | sh1[y];
                    uint32_t s_h = s_cur | (y > 0 ? (sh0[y - 1u] | sh1[y - 1u]) : 0u) | (y + 1u < H ? (sh0[y + 1u] | sh1[y + 1u]) : 0u);
                    uint32_t s_w = (sw0[y] | sw1[y]) | (y > 0 ? (sw0[y - 1u] | sw1[y - 1u]) : 0u) | (y + 1u < H ? (sw0[y + 1u] | sw1[y + 1u]) : 0u);
                    uint32_t s_l = (sl0[y] | sl1[y]) | (y > 0 ? (sl0[y - 1u] | sl1[y - 1u]) : 0u) | (y + 1u < H ? (sl0[y + 1u] | sl1[y + 1u]) : 0u);
                    uint64_t sb0, sb1, sb2, sb3, sb4; unsigned sp0, sp1, sp2, sp3, sp4;
                    unsigned sc = ctx64_5t(s_cur, s_h, sw0[y] | sw1[y], s_w, s_l, s_allow, &sb0, &sb1, &sb2, &sb3, &sb4, &sp0, &sp1, &sp2, &sp3, &sp4);
                    if (sc > 2u) sc = 2u;
                    if (spos[sc] >= soff[sc] + scnt[sc]) { ok_x = 0; break; }
                    unsigned s = 0;
                    if (!unrank64_5t(ws->s3[spos[sc]++], sb0, sb1, sb2, sb3, sb4, s_allow, sp0, sp1, sp2, sp3, sp4, &s) || s >= NW) { ok_x = 0; break; }
                    uint64_t allow = (s + 1u == NW && (W & 63u)) ? ((1ULL << (W & 63u)) - 1ULL) : ~0ULL;
                    uint64_t mh = gh0[(size_t)y * NW + s] | gh1[(size_t)y * NW + s];
                    uint64_t wh = wf_dilate3(gh0, gh1, y, s, NW, H);
                    uint64_t mw = gw0[(size_t)y * NW + s] | gw1[(size_t)y * NW + s];
                    uint64_t ww = wf_dilate3(gw0, gw1, y, s, NW, H);
                    uint64_t ml = gl0[(size_t)y * NW + s] | gl1[(size_t)y * NW + s];
                    uint64_t w5 = ww | (ww << 1) | (ww >> 1);
                    uint64_t bb0, bb1, bb2, bb3, bb4; unsigned bp0, bp1, bp2, bp3, bp4;
                    unsigned bc = ctx64_5t(mh, wh & ~mh, mw | ww, w5, ml, allow, &bb0, &bb1, &bb2, &bb3, &bb4, &bp0, &bp1, &bp2, &bp3, &bp4);
                    if (bpos[bc] >= boff[bc] + bcnt[bc]) { ok_x = 0; break; }
                    unsigned bit = 0;
                    if (!unrank64_5t(ws->s4[bpos[bc]++], bb0, bb1, bb2, bb3, bb4, allow, bp0, bp1, bp2, bp3, bp4, &bit)) { ok_x = 0; break; }
                    x = (s << 6) | bit;
                    for (unsigned k = 7u; k > 0u; --k) r8[y][k] = r8[y][k - 1u];
                    r8[y][0] = (uint16_t)x;
                } else { ok_x = 0; break; }
                unsigned s = x >> 6, bit = x & 63u;
                uint64_t bm = 1ULL << bit;
                uint32_t idx = (uint32_t)((size_t)y * NW + s);
                th0[nth0] = idx; nth0 += (gh0[idx] == 0ULL); gh0[idx] |= bm;
                tw0[ntw0] = idx; ntw0 += (gw0[idx] == 0ULL); gw0[idx] |= bm;
                tl0[ntl0] = idx; ntl0 += (gl0[idx] == 0ULL); gl0[idx] |= bm;
                sh0[y] |= 1u << s; sw0[y] |= 1u << s; sl0[y] |= 1u << s;
                ws->x_a[i] = (uint16_t)x;
                py = (uint16_t)y;
            }
            for (unsigned k = 0; k < nth0; ++k) gh0[th0[k]] = 0ULL;
            for (unsigned k = 0; k < nth1; ++k) gh1[th1[k]] = 0ULL;
            for (unsigned k = 0; k < ntw0; ++k) gw0[tw0[k]] = 0ULL;
            for (unsigned k = 0; k < ntw1; ++k) gw1[tw1[k]] = 0ULL;
            for (unsigned k = 0; k < ntl0; ++k) gl0[tl0[k]] = 0ULL;
            for (unsigned k = 0; k < ntl1; ++k) gl1[tl1[k]] = 0ULL;
            if (!ok_x) return 0;
            for (unsigned c0 = 0; c0 < 4u; ++c0) if (mpos[c0] != moff[c0] + mcnt[c0]) return 0;
            for (unsigned c0 = 0; c0 < 3u; ++c0) if (spos[c0] != soff[c0] + scnt[c0]) return 0;
            for (unsigned c0 = 0; c0 < 4u; ++c0) if (bpos[c0] != boff[c0] + bcnt[c0]) return 0;
            return 1;
        }
        if (x_mode == 6u) {
            if (p >= end) return 0;
            unsigned nt = *p++;
            if (nt < 1u || nt > 15u || (size_t)(end - p) < nt * 2u) return 0;
            uint8_t *rmap = ws->row_map;
            memset(rmap, (int)nt, H);
            for (unsigned k = 0; k < nt; ++k) {
                uint16_t ry = rd16(p); p += 2u;
                if (ry >= H) return 0;
                rmap[ry] = (uint8_t)k;
            }
            uint32_t xcnt[16], xoff[16], xpos[16];
            if (!decode_ctx_planes(&p, end, m, nt + 1u, ws->s4, xcnt, xoff, ws) || p != end) return 0;
            memcpy(xpos, xoff, (nt + 1u) * 4u);
            for (unsigned i = 0; i < m; ++i) {
                unsigned b = rmap[ws->y_a[i]];
                if (xpos[b] >= xoff[b] + xcnt[b]) return 0;
                uint16_t x = ws->s4[xpos[b]++];
                if (x >= W) return 0;
                ws->x_a[i] = x;
            }
            for (unsigned b = 0; b <= nt; ++b) if (xpos[b] != xoff[b] + xcnt[b]) return 0;
            return 1;
        }
        return 0;
    }
    if (mode == SP_ROWBAND_FAST) {
        if (p >= end || H > 2048u) return 0;
        unsigned cfg = *p++;
        if (cfg & 1u) {
            unsigned nt = (cfg >> 1) & 15u;
            if (nt < 1u || nt > 15u || (size_t)(end - p) < nt * 2u) return 0;
            uint8_t *rmap = ws->row_map;
            memset(rmap, (int)nt, H);
            for (unsigned k = 0; k < nt; ++k) {
                uint16_t ry = rd16(p); p += 2u;
                if (ry >= H) return 0;
                rmap[ry] = (uint8_t)k;
            }
            const uint8_t *py; size_t ly;
            if (!get_blob(&p, end, &py, &ly) || !decode_plane(py, ly, ws->y_a, m, &ws->P[0], ws->tmp_b8)) return 0;
            unsigned bcnt[16] = {0}, boff[16] = {0}, acc = 0;
            for (unsigned b = 0; b <= nt; ++b) {
                if (!get_vu(&p, end, &bcnt[b]) || bcnt[b] > m - acc) return 0;
                boff[b] = acc;
                if (bcnt[b]) {
                    const uint8_t *px; size_t lx;
                    if (!get_blob(&p, end, &px, &lx) || !decode_plane(px, lx, ws->s4 + acc, bcnt[b], &ws->P[0], ws->tmp_b8)) return 0;
                }
                acc += bcnt[b];
            }
            if (acc != m || p != end) return 0;
            unsigned bcur[16]; memcpy(bcur, boff, sizeof(bcur));
            for (unsigned i = 0; i < m; ++i) {
                uint16_t y = ws->y_a[i];
                if (y >= H) return 0;
                unsigned b = rmap[y];
                if (bcur[b] >= boff[b] + bcnt[b]) return 0;
                uint16_t x = ws->s4[bcur[b]++];
                if (x >= W) return 0;
                ws->x_a[i] = x;
            }
            return 1;
        }
        unsigned nbi = (cfg >> 1) & 3u;
        const unsigned nb_opts[3] = { 8u, 16u, 4u };
        const unsigned xsh_opts[3] = { 0u, 2u, 3u };
        unsigned xsi = (cfg >> 3) & 3u;
        unsigned ym_rb = (cfg >> 5) & 3u;
        unsigned split_sy = (cfg >> 7) & 1u;
        if (nbi >= 3u || xsi >= 3u) return 0;
        unsigned NB = nb_opts[nbi], xsh = xsh_opts[xsi];
        uint32_t n_sy = 0;
        if (!split_sy) {
            const uint8_t *ps; size_t ls;
            if (!get_vu(&p, end, &n_sy) || n_sy > m || !get_blob(&p, end, &ps, &ls)) return 0;
            if (!decode_bit_plane_u64(ps, ls, ws->b64_0, m, &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
        } else {
            uint32_t n0, n1;
            if (!get_vu(&p, end, &n0) || !get_vu(&p, end, &n1) || !get_vu(&p, end, &n_sy) || n0 + n1 != m || n_sy > m) return 0;
            if (n0) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u64(b, l, ws->b64_1, n0, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
            if (n1) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u64(b, l, ws->b64_2, n1, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
            unsigned p0 = 0, p1 = 0;
            for (unsigned i0 = 0; i0 < m; i0 += 64u) {
                unsigned cnt = m - i0 < 64u ? m - i0 : 64u;
                uint64_t T = 0, valid = cnt == 64u ? ~0ULL : (1ULL << cnt) - 1ULL;
#if OES6_AVX512
                if (i0 > 0 && cnt == 64u) {
                    for (unsigned q = 0; q < 8u; ++q) {
                        __mmask8 tm = _mm512_cmpeq_epi64_mask(_mm512_loadu_si512(ws->t_a + i0 + q * 8u), _mm512_loadu_si512(ws->t_a + i0 + q * 8u - 1u));
                        T |= (uint64_t)tm << (q * 8u);
                    }
                } else
#endif
                for (unsigned k = 0; k < cnt; ++k) {
                    unsigned i = i0 + k;
                    if (i > 0 && ws->t_a[i] == ws->t_a[i - 1]) T |= 1ULL << k;
                }
                uint64_t m0 = ~T & valid, m1 = T & valid;
                unsigned k0 = (unsigned)__builtin_popcountll(m0), k1 = (unsigned)__builtin_popcountll(m1);
                if (p0 + k0 > n0 || p1 + k1 > n1) return 0;
                ws->b64_0[i0 >> 6] = deposit_u64(take_bits_u64(ws->b64_1, p0, k0), m0)
                                   | deposit_u64(take_bits_u64(ws->b64_2, p1, k1), m1);
                p0 += k0; p1 += k1;
            }
            if (p0 != n0 || p1 != n1) return 0;
        }
        unsigned n_ns = m - n_sy;
        if (n_sy) {
            const uint8_t *pdx; size_t ldx;
            if (!get_blob(&p, end, &pdx, &ldx) || !decode_plane(pdx, ldx, ws->s1, n_sy, &ws->P[0], ws->tmp_b8)) return 0;
            unzz16_array(ws->s1, n_sy);
        }
        if (ym_rb == 0u) {
            const uint8_t *py; size_t ly;
            if (!get_blob(&p, end, &py, &ly) || !decode_plane(py, ly, ws->s3, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
            unzz16_array(ws->s3, n_ns);
            uint16_t y = 0;
            for (unsigned i = 0; i < n_ns; ++i) { y = (uint16_t)((int)y + (int)(int16_t)ws->s3[i]); if (y >= H) return 0; ws->s3[i] = y; }
        } else if (ym_rb == 1u) {
            uint32_t ndn = 0, ndp = 0;
            if (!get_vu(&p, end, &ndn) || !get_vu(&p, end, &ndp) || ndn + ndp != n_ns) return 0;
            if (ndn) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s2, ndn, &ws->P[0], ws->tmp_b8)) return 0; unzz16_array(ws->s2, ndn); }
            if (ndp) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s5, ndp, &ws->P[0], ws->tmp_b8)) return 0; unzz16_array(ws->s5, ndp); }
            unsigned pn = 0, pp = 0; int prev_dy = 0; uint16_t y = 0;
            ws->s2[ndn] = 0; ws->s5[ndp] = 0;
            for (unsigned i = 0; i < n_ns; ++i) {
                unsigned neg = (unsigned)(prev_dy >> 31) & 1u;
                int dy = neg ? (int)(int16_t)ws->s2[pn] : (int)(int16_t)ws->s5[pp];
                pn += neg; pp += (neg ^ 1u);
                y = (uint16_t)((int)y + dy);
                if (y >= H) return 0;
                ws->s3[i] = y;
                prev_dy = dy;
            }
            if (pn != ndn || pp != ndp) return 0;
        } else if (ym_rb == 2u) {
            uint32_t cnt4[4] = {0}, off4[4] = {0}, pos4[4] = {0}, a4 = 0;
            for (int c0 = 0; c0 < 4; ++c0) {
                if (!get_vu(&p, end, &cnt4[c0]) || cnt4[c0] > n_ns - a4) return 0;
                off4[c0] = a4; pos4[c0] = a4;
                if (cnt4[c0]) {
                    const uint8_t *b; size_t l;
                    if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s2 + a4, cnt4[c0], &ws->P[0], ws->tmp_b8)) return 0;
                }
                a4 += cnt4[c0];
            }
            if (a4 != n_ns) return 0;
            uint16_t py = 0;
            for (unsigned i = 0; i < n_ns; ++i) {
                unsigned c0 = py & 3u;
                if (pos4[c0] >= off4[c0] + cnt4[c0]) return 0;
                py = (uint16_t)(py ^ ws->s2[pos4[c0]++]);
                if (py >= H) return 0;
                ws->s3[i] = py;
            }
            if (pos4[0] != off4[0] + cnt4[0] || pos4[1] != off4[1] + cnt4[1] || pos4[2] != off4[2] + cnt4[2] || pos4[3] != off4[3] + cnt4[3]) return 0;
        } else {
            uint32_t cnt8[8] = {0}, off8[8] = {0}, pos8[8] = {0}, a8 = 0;
            for (int c0 = 0; c0 < 8; ++c0) {
                if (!get_vu(&p, end, &cnt8[c0]) || cnt8[c0] > n_ns - a8) return 0;
                off8[c0] = a8; pos8[c0] = a8;
                if (cnt8[c0]) {
                    const uint8_t *b; size_t l;
                    if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s2 + a8, cnt8[c0], &ws->P[0], ws->tmp_b8)) return 0;
                    unzz16_array(ws->s2 + a8, cnt8[c0]);
                }
                a8 += cnt8[c0];
            }
            if (a8 != n_ns) return 0;
            int pdy = 0; uint16_t py = 0;
            for (unsigned i = 0; i < n_ns; ++i) {
                unsigned c0 = (((unsigned)(pdy >> 31) & 1u) << 2) | (py & 3u);
                if (pos8[c0] >= off8[c0] + cnt8[c0]) return 0;
                int dy = (int)(int16_t)ws->s2[pos8[c0]++];
                py = (uint16_t)((int)py + dy);
                if (py >= H) return 0;
                ws->s3[i] = py;
                pdy = dy;
            }
            for (int c0 = 0; c0 < 8; ++c0) if (pos8[c0] != off8[c0] + cnt8[c0]) return 0;
        }
        if (xsh) {
            const uint8_t *plo; size_t llo;
            if (!get_blob(&p, end, &plo, &llo) || !decode_plane(plo, llo, ws->s5, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
        }
        unsigned bcnt[16] = {0}, boff[16] = {0}, acc = 0;
        for (unsigned b = 0; b < NB; ++b) {
            if (!get_vu(&p, end, &bcnt[b]) || bcnt[b] > n_ns - acc) return 0;
            boff[b] = acc;
            if (bcnt[b]) {
                const uint8_t *px; size_t lx;
                if (!get_blob(&p, end, &px, &lx) || !decode_plane(px, lx, ws->s4 + acc, bcnt[b], &ws->P[0], ws->tmp_b8)) return 0;
            }
            acc += bcnt[b];
        }
        if (acc != n_ns || p != end) return 0;
        const uint8_t *yb_lut = (NB == 16u) ? ws->lut_b16 : ws->lut_b8;
        unsigned bsh_nb4 = (NB == 4u) ? 1u : 0u;
        unsigned bcur[16]; memcpy(bcur, boff, sizeof(bcur));
        if (xsh == 0u) {
            for (unsigned i = 0; i < n_ns; ++i) {
                unsigned b = yb_lut[ws->s3[i]] >> bsh_nb4;
                if (bcur[b] >= boff[b] + bcnt[b]) return 0;
                uint16_t x = ws->s4[bcur[b]++];
                if (x >= W) return 0;
                ws->s2[i] = x;
            }
        } else {
            for (unsigned i = 0; i < n_ns; ++i) {
                unsigned b = yb_lut[ws->s3[i]] >> bsh_nb4;
                if (bcur[b] >= boff[b] + bcnt[b]) return 0;
                uint16_t x = (uint16_t)((ws->s4[bcur[b]++] << xsh) | ws->s5[i]);
                if (x >= W) return 0;
                ws->s2[i] = x;
            }
        }
        const uint16_t *x_ns = ws->s2, *y_ns = ws->s3, *dx_sy = ws->s1;
        uint16_t px = 0, py = 0;
        unsigned isy = 0, ins = 0, i = 0;
#if OES6_AVX512
        const __m256i sh1 = _mm256_setr_epi16(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
        const __m256i sh2 = _mm256_setr_epi16(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
        const __m256i sh4 = _mm256_setr_epi16(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        const __m256i sh8 = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
        for (; i + 16u <= m; i += 16u) {
            uint16_t fm = (uint16_t)((ws->b64_0[i >> 6] >> (i & 63u)) & 0xffffu);
            unsigned csy = (unsigned)__builtin_popcount(fm);
            unsigned cns = 16u - csy;
            if (isy + csy > n_sy || ins + cns > n_ns) return 0;
            if (fm == 0u) {
                _mm256_storeu_si256((__m256i *)(ws->x_a + i), _mm256_loadu_si256((const __m256i *)(x_ns + ins)));
                _mm256_storeu_si256((__m256i *)(ws->y_a + i), _mm256_loadu_si256((const __m256i *)(y_ns + ins)));
                ins += 16u; px = ws->x_a[i + 15u]; py = ws->y_a[i + 15u]; continue;
            }
            __mmask16 km = (__mmask16)fm, kn = (__mmask16)(~fm);
            __m256i xv = _mm256_or_si256(_mm256_maskz_expandloadu_epi16(kn, x_ns + ins),
                                         _mm256_maskz_expandloadu_epi16(km, dx_sy + isy));
            __m256i yv = _mm256_maskz_expandloadu_epi16(kn, y_ns + ins);
            isy += csy; ins += cns;
            if (fm & 1u) {
                xv = _mm256_mask_add_epi16(xv, 1, xv, _mm256_set1_epi16((short)px));
                yv = _mm256_mask_mov_epi16(yv, 1, _mm256_set1_epi16((short)py));
            }
            uint16_t m1 = fm & (uint16_t)~1u;
            if (m1) {
                xv = _mm256_mask_add_epi16(xv, (__mmask16)m1, xv, _mm256_permutexvar_epi16(sh1, xv));
                yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m1, sh1, yv);
                uint16_t m2 = m1 & (uint16_t)(m1 << 1);
                if (m2) {
                    xv = _mm256_mask_add_epi16(xv, (__mmask16)m2, xv, _mm256_permutexvar_epi16(sh2, xv));
                    yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m2, sh2, yv);
                    uint16_t m4 = m2 & (uint16_t)(m2 << 2);
                    if (m4) {
                        xv = _mm256_mask_add_epi16(xv, (__mmask16)m4, xv, _mm256_permutexvar_epi16(sh4, xv));
                        yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m4, sh4, yv);
                        uint16_t m8 = m4 & (uint16_t)(m4 << 4);
                        if (m8) {
                            xv = _mm256_mask_add_epi16(xv, (__mmask16)m8, xv, _mm256_permutexvar_epi16(sh8, xv));
                            yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m8, sh8, yv);
                        }
                    }
                }
            }
            _mm256_storeu_si256((__m256i *)(ws->x_a + i), xv);
            _mm256_storeu_si256((__m256i *)(ws->y_a + i), yv);
            px = ws->x_a[i + 15u]; py = ws->y_a[i + 15u];
        }
#endif
        for (; i < m; ++i) {
            unsigned f = (unsigned)((ws->b64_0[i >> 6] >> (i & 63u)) & 1ULL);
            if (f) { if (isy >= n_sy) return 0; px = (uint16_t)((int)px + (int)(int16_t)dx_sy[isy++]); }
            else { if (ins >= n_ns) return 0; px = x_ns[ins]; py = y_ns[ins]; ++ins; }
            ws->x_a[i] = px; ws->y_a[i] = py;
        }
        return isy == n_sy && ins == n_ns;
    }
    if (mode == SP_ROW_MTF32) {
        if (p >= end || H > 2048u) return 0;
        init_mtf32_tables();
        unsigned cfg = *p++;
        unsigned xor1 = cfg & 1u, ymode = (cfg >> 1) & 3u, xm = (cfg >> 5) & 3u;
        uint32_t n_ns = 0, n0 = 0, n1 = 0;
        if (!get_vu(&p, end, &n_ns) || !get_vu(&p, end, &n0) || !get_vu(&p, end, &n1) || n0 + n1 != m || n_ns > m) return 0;
        if (n0) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u64(b, l, ws->b64_1, n0, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
        if (n1) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u64(b, l, ws->b64_2, n1, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
        {
            unsigned p0 = 0, p1 = 0;
            for (unsigned i0 = 0; i0 < m; i0 += 64u) {
                unsigned cnt = m - i0 < 64u ? m - i0 : 64u;
                uint64_t T = 0, valid = cnt == 64u ? ~0ULL : (1ULL << cnt) - 1ULL;
#if OES6_AVX512
                if (i0 > 0 && cnt == 64u) {
                    for (unsigned q = 0; q < 8u; ++q) {
                        __mmask8 tm = _mm512_cmpeq_epi64_mask(_mm512_loadu_si512(ws->t_a + i0 + q * 8u), _mm512_loadu_si512(ws->t_a + i0 + q * 8u - 1u));
                        T |= (uint64_t)tm << (q * 8u);
                    }
                } else
#endif
                for (unsigned k = 0; k < cnt; ++k) {
                    unsigned i = i0 + k;
                    if (i > 0 && ws->t_a[i] == ws->t_a[i - 1]) T |= 1ULL << k;
                }
                uint64_t m0 = ~T & valid, m1 = T & valid;
                unsigned k0 = (unsigned)__builtin_popcountll(m0), k1 = (unsigned)__builtin_popcountll(m1);
                if (p0 + k0 > n0 || p1 + k1 > n1) return 0;
                ws->b64_0[i0 >> 6] = deposit_u64(take_bits_u64(ws->b64_1, p0, k0), m0)
                                   | deposit_u64(take_bits_u64(ws->b64_2, p1, k1), m1);
                p0 += k0; p1 += k1;
            }
            if (p0 != n0 || p1 != n1) return 0;
        }
        if (ymode == 0u) {
            const uint8_t *b; size_t l;
            if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s2, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
            unzz16_array(ws->s2, n_ns);
            uint16_t y = 0;
            for (unsigned i = 0; i < n_ns; ++i) { y = (uint16_t)((int)y + (int)(int16_t)ws->s2[i]); if (y >= H) return 0; ws->s2[i] = y; }
        } else if (ymode == 2u) {
            const uint8_t *b; size_t l;
            if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s3, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
            uint32_t n_my = 0;
            if (!get_vu(&p, end, &n_my) || n_my > n_ns) return 0;
            if (n_my) {
                const uint8_t *bm; size_t lm;
                if (!get_blob(&p, end, &bm, &lm) || !decode_plane(bm, lm, ws->s5, n_my, &ws->P[0], ws->tmp_b8)) return 0;
            }
            ws->s5[n_my] = 0;
            unsigned bad = 0;
            decode_mtf32_y(ws->s3, n_ns, ws->s5, n_my, H, ws->s2, &bad);
            if (bad) return 0;
        } else if (ymode == 3u) {
            uint32_t cnt4[4] = {0}, off4[4] = {0}, pos4[4] = {0}, a4 = 0;
            for (int c0 = 0; c0 < 4; ++c0) {
                if (!get_vu(&p, end, &cnt4[c0]) || cnt4[c0] > n_ns - a4) return 0;
                off4[c0] = a4; pos4[c0] = a4;
                if (cnt4[c0]) {
                    const uint8_t *b; size_t l;
                    if (!get_blob(&p, end, &b, &l) || !decode_plane(b, l, ws->s3 + a4, cnt4[c0], &ws->P[0], ws->tmp_b8)) return 0;
                }
                a4 += cnt4[c0];
            }
            if (a4 != n_ns) return 0;
            uint16_t pyx = 0;
            for (unsigned i = 0; i < n_ns; ++i) {
                unsigned c0 = pyx & 3u;
                if (pos4[c0] >= off4[c0] + cnt4[c0]) return 0;
                pyx = (uint16_t)(pyx ^ ws->s3[pos4[c0]++]);
                if (pyx >= H) return 0;
                ws->s2[i] = pyx;
            }
            if (pos4[0] != off4[0] + cnt4[0] || pos4[1] != off4[1] + cnt4[1] || pos4[2] != off4[2] + cnt4[2] || pos4[3] != off4[3] + cnt4[3]) return 0;
        } else if (ymode == 1u) {
            unsigned sb_len = (n_ns + 3u) / 4u;
            for (unsigned b = 0; b < 4u; ++b) {
                unsigned i0 = b * sb_len, i1 = i0 + sb_len < n_ns ? i0 + sb_len : n_ns;
                const uint8_t *bl; size_t ll;
                if (!get_blob(&p, end, &bl, &ll) || !decode_plane(bl, ll, ws->s2 + i0, i1 - i0, &ws->P[0], ws->tmp_b8)) return 0;
            }
            for (unsigned i = 0; i < n_ns; ++i) if (ws->s2[i] >= H) return 0;
        } else return 0;
        const uint8_t *px; size_t lx;
        if (!get_blob(&p, end, &px, &lx)) return 0;
        uint32_t n_mx = 0;
        const uint8_t *bm = NULL; size_t lm = 0;
        if (xm) {
            if (!get_vu(&p, end, &n_mx) || n_mx > m) return 0;
            if (n_mx && !get_blob(&p, end, &bm, &lm)) return 0;
        }
        if (p != end) return 0;
        if (xm == 3u) {
            int r1 = plane_begin(px, lx, ws->s3, m, &ws->P[0], ws->tmp_b8);
            int r2 = n_mx ? plane_begin(bm, lm, ws->s5, n_mx, &ws->P[1], ws->tmp_b8) : 1;
            if (!r1 || !r2) return 0;
            if (r1 == 2) ans_init_state(&ws->P[0]);
            if (r2 == 2) ans_init_state(&ws->P[1]);
            PlaneDec *Q[2]; unsigned nq = 0;
            if (r1 == 2) Q[nq++] = &ws->P[0];
            if (r2 == 2) Q[nq++] = &ws->P[1];
            if (nq && n_mx && !ans_step_multi(Q, nq, n_mx)) return 0;
            if (r2 == 2 && !ans_finish_one(&ws->P[1], n_mx)) return 0;
            if (r1 == 2) {
                if (m > ws->P[0].done) {
                    Q[0] = &ws->P[0];
                    if (!ans_step_multi(Q, 1, m - ws->P[0].done)) return 0;
                }
                if (!ans_finish_one(&ws->P[0], m)) return 0;
            }
            ws->s5[n_mx] = 0;
            ws->s2[n_ns] = 0;
            unsigned ins = 0, i = 0; uint16_t py = 0;
#if OES6_AVX512
            const __m256i sh1 = _mm256_setr_epi16(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
            const __m256i sh2 = _mm256_setr_epi16(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
            const __m256i sh4 = _mm256_setr_epi16(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
            const __m256i sh8 = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
            for (; i + 16u <= m; i += 16u) {
                uint16_t fm = (uint16_t)((ws->b64_0[i >> 6] >> (i & 63u)) & 0xffffu);
                unsigned cns = 16u - (unsigned)__builtin_popcount(fm);
                if (ins + cns > n_ns) return 0;
                if (fm == 0u) {
                    _mm256_storeu_si256((__m256i *)(ws->y_a + i), _mm256_loadu_si256((const __m256i *)(ws->s2 + ins)));
                    ins += 16u; py = ws->y_a[i + 15u];
                } else {
                    __mmask16 kn = (__mmask16)(~fm);
                    __m256i yv = _mm256_maskz_expandloadu_epi16(kn, ws->s2 + ins);
                    ins += cns;
                    if (fm & 1u) yv = _mm256_mask_mov_epi16(yv, 1, _mm256_set1_epi16((short)py));
                    uint16_t m1 = fm & (uint16_t)~1u;
                    if (m1) {
                        yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m1, sh1, yv);
                        uint16_t m2 = m1 & (uint16_t)(m1 << 1);
                        if (m2) {
                            yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m2, sh2, yv);
                            uint16_t m4 = m2 & (uint16_t)(m2 << 2);
                            if (m4) {
                                yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m4, sh4, yv);
                                uint16_t m8 = m4 & (uint16_t)(m4 << 4);
                                if (m8) yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m8, sh8, yv);
                            }
                        }
                    }
                    _mm256_storeu_si256((__m256i *)(ws->y_a + i), yv);
                    py = ws->y_a[i + 15u];
                }
            }
#endif
            for (; i < m; ++i) {
                unsigned sy = (unsigned)((ws->b64_0[i >> 6] >> (i & 63u)) & 1ULL);
                py = sy ? py : ws->s2[ins];
                ins += (sy ^ 1u);
                ws->y_a[i] = py;
            }
            if (ins != n_ns) return 0;
            return decode_instream_mtf6(ws->s3, ws->y_a, ws->s5, m, n_mx, W, H, ws->row6, ws->x_a);
        }
        if (!decode_plane(px, lx, ws->s3, m, &ws->P[0], ws->tmp_b8)) return 0;
        if (xm) {
            if (n_mx) {
                if (!decode_plane(bm, lm, ws->s5, n_mx, &ws->P[0], ws->tmp_b8)) return 0;
                unzz16_array(ws->s5, n_mx);
            }
            ws->s5[n_mx] = 0;
        }
        ws->s2[n_ns] = 0;
        uint32_t *rcnt = ws->rcnt, *roff = ws->roff, *rcur = ws->rcur;
        memset(rcnt, 0, H * 4u);
        unsigned ins = 0, i = 0; uint16_t py = 0;
#if OES6_AVX512
        const __m256i sh1 = _mm256_setr_epi16(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
        const __m256i sh2 = _mm256_setr_epi16(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
        const __m256i sh4 = _mm256_setr_epi16(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        const __m256i sh8 = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
        for (; i + 16u <= m; i += 16u) {
            uint16_t fm = (uint16_t)((ws->b64_0[i >> 6] >> (i & 63u)) & 0xffffu);
            unsigned cns = 16u - (unsigned)__builtin_popcount(fm);
            if (ins + cns > n_ns) return 0;
            if (fm == 0u) {
                _mm256_storeu_si256((__m256i *)(ws->y_a + i), _mm256_loadu_si256((const __m256i *)(ws->s2 + ins)));
                ins += 16u;
                py = ws->y_a[i + 15u];
            } else {
                __mmask16 kn = (__mmask16)(~fm);
                __m256i yv = _mm256_maskz_expandloadu_epi16(kn, ws->s2 + ins);
                ins += cns;
                if (fm & 1u) yv = _mm256_mask_mov_epi16(yv, 1, _mm256_set1_epi16((short)py));
                uint16_t m1 = fm & (uint16_t)~1u;
                if (m1) {
                    yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m1, sh1, yv);
                    uint16_t m2 = m1 & (uint16_t)(m1 << 1);
                    if (m2) {
                        yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m2, sh2, yv);
                        uint16_t m4 = m2 & (uint16_t)(m2 << 2);
                        if (m4) {
                            yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m4, sh4, yv);
                            uint16_t m8 = m4 & (uint16_t)(m4 << 4);
                            if (m8) yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m8, sh8, yv);
                        }
                    }
                }
                _mm256_storeu_si256((__m256i *)(ws->y_a + i), yv);
                py = ws->y_a[i + 15u];
            }
            for (unsigned q = 0; q < 16u; ++q) ++rcnt[ws->y_a[i + q]];
        }
#endif
        for (; i < m; ++i) {
            unsigned sy = (unsigned)((ws->b64_0[i >> 6] >> (i & 63u)) & 1ULL);
            py = sy ? py : ws->s2[ins];
            ins += (sy ^ 1u);
            ws->y_a[i] = py;
            ++rcnt[py];
        }
        if (ins != n_ns) return 0;
        uint32_t acc = 0;
        for (unsigned y = 0; y < H; ++y) { roff[y] = acc; rcur[y] = acc; acc += rcnt[y]; }
        if (xm == 0u) {
            unzz16_array(ws->s3, m);
            for (unsigned y = 0; y < H; ++y) {
                uint32_t a = roff[y], cnt = rcnt[y];
                uint16_t x = 0;
                for (uint32_t j = 0; j < cnt; ++j) {
                    x = (uint16_t)((int)x + (int)(int16_t)ws->s3[a + j]);
                    if (x >= W) return 0;
                    ws->s4[a + j] = (uint16_t)(x ^ xor1);
                }
            }
        } else {
            uint16_t esc_s = (xm == 1u) ? 41u : ((xm == 2u) ? 15u : 6u);
            uint32_t rmiss_off[2048];
            uint32_t m_acc = 0;
            for (unsigned y = 0; y < H; ++y) {
                rmiss_off[y] = m_acc;
                uint32_t a = roff[y], cnt = rcnt[y];
                if (!cnt) continue;
                uint32_t cm = 0;
                const uint16_t *sp = ws->s3 + a;
                uint32_t j = 0;
#if OES6_AVX512
                const __m512i ve = _mm512_set1_epi16((short)esc_s);
                for (; j + 32u <= cnt; j += 32u) cm += (uint32_t)__builtin_popcount(_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(sp + j), ve));
#endif
                for (; j < cnt; ++j) cm += (sp[j] == esc_s);
                m_acc += cm;
            }
            if (m_acc != n_mx) return 0;
            unsigned bad = 0;
            if (xm == 1u) decode_mtf32_x_rows4(ws->s3, (const int16_t *)ws->s5, roff, rcnt, rmiss_off, H, W, ws->s4, &bad);
            else if (xm == 2u) decode_mtf6_x_rows4(ws->s3, (const int16_t *)ws->s5, roff, rcnt, rmiss_off, H, W, ws->s4, &bad);
            else decode_pure_mtf6_x_rows4(ws->s3, ws->s5, roff, rcnt, rmiss_off, H, W, ws->s4, &bad);
            if (bad) return 0;
            if (xor1) {
                for (unsigned i = 0; i < m; ++i) ws->s4[i] ^= 1u;
            }
        }
        for (unsigned i = 0; i < m; ++i) ws->x_a[i] = ws->s4[rcur[ws->y_a[i]]++];
        return 1;
    }

    if (mode == SP_RO_TILE) {
        if (p >= end) return 0;
        unsigned cfg = *p++;
        unsigned sh = cfg & 3u, use_dy = (cfg >> 2) & 1u, split_sy = (cfg >> 3) & 1u;
        unsigned ni = (cfg >> 4) & 3u, use_mtf = (cfg >> 6) & 1u, use_rle = (cfg >> 7) & 1u;
        const unsigned NSB_RO[4] = { 1u, 4u, 8u, 16u };
        if (ni >= 4u) return 0;
        unsigned nsb = sh ? NSB_RO[ni] : 1u;
        uint32_t n_sy = 0;
        if (use_rle) {
            if (!decode_sy_rle_b64(&p, end, m, &n_sy, ws)) return 0;
        } else if (!split_sy) {
            const uint8_t *ps; size_t ls;
            if (!get_vu(&p, end, &n_sy) || n_sy > m) return 0;
            if (!get_blob(&p, end, &ps, &ls) || !decode_bit_plane_u64(ps, ls, ws->b64_0, m, &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
        } else {
            uint32_t n0, n1;
            if (!get_vu(&p, end, &n0) || !get_vu(&p, end, &n1) || !get_vu(&p, end, &n_sy) || n0 + n1 != m || n_sy > m) return 0;
            if (n0) { const uint8_t *ps; size_t ls; if (!get_blob(&p, end, &ps, &ls) || !decode_bit_plane_u64(ps, ls, ws->b64_1, n0, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
            if (n1) { const uint8_t *ps; size_t ls; if (!get_blob(&p, end, &ps, &ls) || !decode_bit_plane_u64(ps, ls, ws->b64_2, n1, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
            unsigned p0 = 0, p1 = 0;
            for (unsigned i0 = 0; i0 < m; i0 += 64u) {
                unsigned cnt = m - i0 < 64u ? m - i0 : 64u;
                uint64_t T = 0, valid = cnt == 64u ? ~0ULL : (1ULL << cnt) - 1ULL;
#if OES6_AVX512
                if (i0 > 0 && cnt == 64u) {
                    for (unsigned q = 0; q < 8u; ++q) {
                        __mmask8 tm = _mm512_cmpeq_epi64_mask(_mm512_loadu_si512(ws->t_a + i0 + q * 8u), _mm512_loadu_si512(ws->t_a + i0 + q * 8u - 1u));
                        T |= (uint64_t)tm << (q * 8u);
                    }
                } else
#endif
                for (unsigned k = 0; k < cnt; ++k) {
                    unsigned i = i0 + k;
                    if (i > 0 && ws->t_a[i] == ws->t_a[i - 1]) T |= 1ULL << k;
                }
                uint64_t m0 = ~T & valid, m1 = T & valid;
                unsigned k0 = (unsigned)__builtin_popcountll(m0), k1 = (unsigned)__builtin_popcountll(m1);
                if (p0 + k0 > n0 || p1 + k1 > n1) return 0;
                ws->b64_0[i0 >> 6] = deposit_u64(take_bits_u64(ws->b64_1, p0, k0), m0)
                                   | deposit_u64(take_bits_u64(ws->b64_2, p1, k1), m1);
                p0 += k0; p1 += k1;
            }
            if (p0 != n0 || p1 != n1) return 0;
        }
        unsigned n_ns = m - n_sy;
        const uint8_t *pdx = NULL; size_t ldx = 0;
        if (n_sy && !get_blob(&p, end, &pdx, &ldx)) return 0;
        int rdx = n_sy ? plane_begin(pdx, ldx, ws->s1, n_sy, &ws->P[3], ws->tmp_b8) : 1;
        if (!rdx) return 0;
        if (rdx == 2) ans_init_state(&ws->P[3]);

        if (sh == 0u) {
            if (ni == 1u) {
                unsigned sbl = (n_ns + 3u) / 4u;
                for (unsigned b = 0; b < 4u; ++b) {
                    unsigned i0 = b * sbl, i1 = i0 + sbl < n_ns ? i0 + sbl : n_ns, cnt = i1 - i0;
                    const uint8_t *px, *py; size_t lx, ly;
                    if (!get_blob(&p, end, &px, &lx) || !get_blob(&p, end, &py, &ly)) return 0;
                    int rx = plane_begin(px, lx, ws->s2 + i0, cnt, &ws->P[1], ws->tmp_b8);
                    int ry = plane_begin(py, ly, ws->s3 + i0, cnt, &ws->P[2], ws->tmp_b8);
                    if (!rx || !ry) return 0;
                    PlaneDec *Q[2]; unsigned nq = 0;
                    if (rx == 2) { ans_init_state(&ws->P[1]); Q[nq++] = &ws->P[1]; }
                    if (ry == 2) { ans_init_state(&ws->P[2]); Q[nq++] = &ws->P[2]; }
                    if (nq && !ans_step_multi(Q, nq, cnt)) return 0;
                    if (rx == 2 && !ans_finish_one(&ws->P[1], cnt)) return 0;
                    if (ry == 2 && !ans_finish_one(&ws->P[2], cnt)) return 0;
                }
                if (p != end) return 0;
                if (rdx == 2) {
                    PlaneDec *Q[1] = { &ws->P[3] };
                    if (!ans_step_multi(Q, 1, n_sy) || !ans_finish_one(&ws->P[3], n_sy)) return 0;
                }
            } else {
                const uint8_t *px, *py; size_t lx, ly;
                if (!get_blob(&p, end, &px, &lx) || !get_blob(&p, end, &py, &ly) || p != end) return 0;
                int rx = plane_begin(px, lx, ws->s2, n_ns, &ws->P[1], ws->tmp_b8);
                int ry = plane_begin(py, ly, ws->s3, n_ns, &ws->P[2], ws->tmp_b8);
                if (!rx || !ry) return 0;
                if (rx == 2) ans_init_state(&ws->P[1]);
                if (ry == 2) ans_init_state(&ws->P[2]);
                unsigned mn = n_ns < n_sy ? n_ns : n_sy;
                PlaneDec *Q[3]; unsigned nq = 0;
                if (rx == 2) Q[nq++] = &ws->P[1];
                if (ry == 2) Q[nq++] = &ws->P[2];
                if (rdx == 2) Q[nq++] = &ws->P[3];
                if (nq && !ans_step_multi(Q, nq, mn)) return 0;
                if (n_ns > mn) {
                    nq = 0;
                    if (rx == 2) Q[nq++] = &ws->P[1];
                    if (ry == 2) Q[nq++] = &ws->P[2];
                    if (nq && !ans_step_multi(Q, nq, n_ns - (mn & ~15u))) return 0;
                }
                if (n_sy > mn && rdx == 2) {
                    Q[0] = &ws->P[3];
                    if (!ans_step_multi(Q, 1, n_sy - ws->P[3].done)) return 0;
                }
                if (rx == 2 && !ans_finish_one(&ws->P[1], n_ns)) return 0;
                if (ry == 2 && !ans_finish_one(&ws->P[2], n_ns)) return 0;
                if (rdx == 2 && !ans_finish_one(&ws->P[3], n_sy)) return 0;
            }
            if (use_dy) {
                unzz16_array(ws->s3, n_ns);
                uint16_t y = 0;
                for (unsigned i = 0; i < n_ns; ++i) {
                    y = (uint16_t)((int)y + (int)(int16_t)ws->s3[i]);
                    if (y >= H) return 0;
                    ws->s3[i] = y;
                }
            } else {
                for (unsigned i = 0; i < n_ns; ++i) if (ws->s3[i] >= H) return 0;
            }
            for (unsigned i = 0; i < n_ns; ++i) if (ws->s2[i] >= W) return 0;
        } else {
            unsigned step = 1u << sh;
            unsigned tw = (W + step - 1u) >> sh, th = (H + step - 1u) >> sh;
            unsigned pw = pow2_bits(tw);
            size_t nt = (size_t)th << pw;
            if (nt > 65535u) return 0;
            const uint8_t *pl_loc; size_t l_loc;
            if (!get_blob(&p, end, &pl_loc, &l_loc)) return 0;
            int rl = plane_begin(pl_loc, l_loc, ws->s3, n_ns, &ws->P[2], ws->tmp_b8);
            if (!rl) return 0;
            if (rl == 2) ans_init_state(&ws->P[2]);
            unsigned sb_len = (n_ns + nsb - 1u) / nsb;
            for (unsigned b = 0; b < nsb; ++b) {
                unsigned i0 = b * sb_len, i1 = i0 + sb_len < n_ns ? i0 + sb_len : n_ns, cnt = i1 - i0;
                const uint8_t *pl_t; size_t l_t;
                if (!get_blob(&p, end, &pl_t, &l_t)) return 0;
                int rt = plane_begin(pl_t, l_t, ws->s2 + i0, cnt, &ws->P[1], ws->tmp_b8);
                if (!rt) return 0;
                if (rt == 2) ans_init_state(&ws->P[1]);
                unsigned c16 = cnt & ~15u;
                unsigned dx_rem = (rdx == 2 && n_sy > ws->P[3].done) ? ((n_sy - ws->P[3].done) & ~15u) : 0u;
                unsigned both = c16 < dx_rem ? c16 : dx_rem;
                if (both) {
                    PlaneDec *Q[3]; unsigned nq = 0;
                    if (rt == 2) Q[nq++] = &ws->P[1];
                    if (rl == 2) Q[nq++] = &ws->P[2];
                    Q[nq++] = &ws->P[3];
                    if (!ans_step_multi(Q, nq, both)) return 0;
                }
                if (c16 > both) {
                    PlaneDec *Q[2]; unsigned nq = 0;
                    if (rt == 2) Q[nq++] = &ws->P[1];
                    if (rl == 2) Q[nq++] = &ws->P[2];
                    if (nq && !ans_step_multi(Q, nq, c16 - both)) return 0;
                }
                if (rt == 2 && !ans_finish_one(&ws->P[1], cnt)) return 0;
            }
            if (p != end) return 0;
            if (rl == 2 && !ans_finish_one(&ws->P[2], n_ns)) return 0;
            if (rdx == 2) {
                if (n_sy > ws->P[3].done) {
                    PlaneDec *Q[1] = { &ws->P[3] };
                    if (!ans_step_multi(Q, 1, n_sy - ws->P[3].done)) return 0;
                }
                if (!ans_finish_one(&ws->P[3], n_sy)) return 0;
            }
            if (use_mtf && !apply_mtf8_decode(ws->s2, ws->s3, n_ns, 1u << (2u * sh), nt, ws->mru)) return 0;
            if (!unpack_tile_pow2(ws->s2, ws->s3, n_ns, sh, pw, W, H, ws->s2, ws->s3)) return 0;
        }
        unzz16_array(ws->s1, n_sy);
        const uint16_t *x_ns = ws->s2, *y_ns = ws->s3, *dx_sy = ws->s1;
        uint16_t px = 0, py = 0;
        unsigned isy = 0, ins = 0, i = 0;
#if OES6_AVX512
        const __m256i sh1 = _mm256_setr_epi16(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
        const __m256i sh2 = _mm256_setr_epi16(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
        const __m256i sh4 = _mm256_setr_epi16(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        const __m256i sh8 = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
        for (; i + 16u <= m; i += 16u) {
            uint16_t fm = (uint16_t)((ws->b64_0[i >> 6] >> (i & 63u)) & 0xffffu);
            unsigned csy = (unsigned)__builtin_popcount(fm);
            unsigned cns = 16u - csy;
            if (isy + csy > n_sy || ins + cns > n_ns) return 0;
            if (fm == 0u) {
                __m256i xv = _mm256_loadu_si256((const __m256i *)(x_ns + ins));
                __m256i yv = _mm256_loadu_si256((const __m256i *)(y_ns + ins));
                _mm256_storeu_si256((__m256i *)(ws->x_a + i), xv);
                _mm256_storeu_si256((__m256i *)(ws->y_a + i), yv);
                ins += 16u;
                px = ws->x_a[i + 15u]; py = ws->y_a[i + 15u];
                continue;
            }
            __mmask16 km = (__mmask16)fm, kn = (__mmask16)(~fm);
            __m256i xv = _mm256_or_si256(_mm256_maskz_expandloadu_epi16(kn, x_ns + ins),
                                         _mm256_maskz_expandloadu_epi16(km, dx_sy + isy));
            __m256i yv = _mm256_maskz_expandloadu_epi16(kn, y_ns + ins);
            isy += csy; ins += cns;
            if (fm & 1u) {
                xv = _mm256_mask_add_epi16(xv, 1, xv, _mm256_set1_epi16((short)px));
                yv = _mm256_mask_mov_epi16(yv, 1, _mm256_set1_epi16((short)py));
            }
            uint16_t m1 = fm & (uint16_t)~1u;
            if (m1) {
                xv = _mm256_mask_add_epi16(xv, (__mmask16)m1, xv, _mm256_permutexvar_epi16(sh1, xv));
                yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m1, sh1, yv);
                uint16_t m2 = m1 & (uint16_t)(m1 << 1);
                if (m2) {
                    xv = _mm256_mask_add_epi16(xv, (__mmask16)m2, xv, _mm256_permutexvar_epi16(sh2, xv));
                    yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m2, sh2, yv);
                    uint16_t m4 = m2 & (uint16_t)(m2 << 2);
                    if (m4) {
                        xv = _mm256_mask_add_epi16(xv, (__mmask16)m4, xv, _mm256_permutexvar_epi16(sh4, xv));
                        yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m4, sh4, yv);
                        uint16_t m8 = m4 & (uint16_t)(m4 << 4);
                        if (m8) {
                            xv = _mm256_mask_add_epi16(xv, (__mmask16)m8, xv, _mm256_permutexvar_epi16(sh8, xv));
                            yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m8, sh8, yv);
                        }
                    }
                }
            }
            _mm256_storeu_si256((__m256i *)(ws->x_a + i), xv);
            _mm256_storeu_si256((__m256i *)(ws->y_a + i), yv);
            px = ws->x_a[i + 15u]; py = ws->y_a[i + 15u];
        }
#endif
        for (; i < m; ++i) {
            unsigned f = (unsigned)((ws->b64_0[i >> 6] >> (i & 63u)) & 1ULL);
            if (f) {
                if (isy >= n_sy) return 0;
                px = (uint16_t)((int)px + (int)(int16_t)dx_sy[isy++]);
            } else {
                if (ins >= n_ns) return 0;
                px = x_ns[ins]; py = y_ns[ins]; ++ins;
            }
            ws->x_a[i] = px; ws->y_a[i] = py;
        }
        return isy == n_sy && ins == n_ns;
    }
    if (mode == SP_CTX_T8_WF) {
        if (p >= end) return 0;
        unsigned T8W = (W + 7u) / 8u, T8H = (H + 7u) / 8u; size_t N8 = (size_t)T8W * T8H;
        unsigned cfg = *p++;
        unsigned ei = cfg >> 2, wf_first = (cfg >> 1) & 1u, use_ro = cfg & 1u;
        const unsigned EP_LIST[3] = { 2048u, 4096u, 16384u };
        if (ei >= 3u) return 0;
        unsigned EP = EP_LIST[ei];
        uint32_t n_sy = 0;
        if (use_ro) {
            const uint8_t *p0; size_t l0;
            if (!get_blob(&p, end, &p0, &l0) || !decode_bit_plane_u8(p0, l0, ws->u8_a, m, &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
            if (!get_vu(&p, end, &n_sy) || n_sy > m) return 0;
            if (n_sy) {
                const uint8_t *pd, *ex; size_t ld, exl;
                if (!get_blob(&p, end, &pd, &ld) || !get_blob(&p, end, &ex, &exl)) return 0;
                if (!decode_plane(pd, ld, ws->s2, n_sy, &ws->P[0], ws->tmp_b8)) return 0;
                sdelta_decode_array(ws->s2, n_sy, ex, exl, ws->d1);
            }
        }
        unsigned n_ns = m - n_sy;
        const uint8_t *p1, *p2; size_t l1, l2;
        if (!get_blob(&p, end, &p1, &l1) || !get_blob(&p, end, &p2, &l2) || p != end) return 0;
        if (!decode_plane(p1, l1, ws->s3, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
        if (!ctx_rans_init(p2, l2, &ws->CR1)) return 0;
        uint64_t *m8_c = ws->m8_c, *m8_p = ws->m8_p;
        uint16_t *tc = ws->touch_c, *tp = ws->touch_p;
        memset(m8_c, 0, N8 * 8u); memset(m8_p, 0, N8 * 8u);
        unsigned ntc = 0, ntp = 0, isy = 0, ins = 0;
        const uint16_t *lx = ws->lut_x[3], *ly = ws->lut_y[3];
        uint16_t px = 0, py = 0;
        for (unsigned e0 = 0; e0 < m; e0 += EP) {
            if (e0) {
                for (unsigned k = 0; k < ntp; ++k) m8_p[tp[k]] = 0;
                uint64_t *tm = m8_p; m8_p = m8_c; m8_c = tm;
                uint16_t *tt = tp; tp = tc; tc = tt;
                ntp = ntc; ntc = 0;
            }
            unsigned e1 = e0 + EP < m ? e0 + EP : m;
            for (unsigned i = e0; i < e1; ++i) {
                unsigned x, y;
                if (use_ro && ws->u8_a[i]) {
                    if (isy >= n_sy) return 0;
                    x = (unsigned)((int)px + (int)ws->d1[isy++]);
                    y = py;
                } else {
                    if (ins >= n_ns) return 0;
                    unsigned id8 = ws->s3[ins++];
                    if (id8 >= N8) return 0;
                    unsigned tx = lx[id8] >> 3, ty = ly[id8] >> 3;
                    uint64_t mh = m8_c[id8] | m8_p[id8];
                    uint64_t mw = dilate8x8_nbr(m8_c, tx, ty, T8W, T8H) | dilate8x8_nbr(m8_p, tx, ty, T8W, T8H);
                    uint64_t m0 = wf_first ? (mw & ~mh) : mh;
                    unsigned c = POP8[__builtin_popcountll(m0)];
                    unsigned rk = ctx_rans_get(&ws->CR1, c);
                    unsigned p8 = unrank64_wf(rk, mh, mw, wf_first);
                    x = lx[id8] | (p8 & 7u);
                    y = ly[id8] | (p8 >> 3);
                }
                ws->x_a[i] = px = (uint16_t)x; ws->y_a[i] = py = (uint16_t)y;
                size_t id8 = (size_t)(y >> 3) * T8W + (x >> 3);
                if (id8 < N8) {
                    tc[ntc] = (uint16_t)id8; ntc += (m8_c[id8] == 0);
                    m8_c[id8] |= 1ULL << (((y & 7u) << 3) | (x & 7u));
                }
            }
        }
        return isy == n_sy && ins == n_ns;
    }
    if (mode == SP_CTX_S64_WF) {
        if (p >= end) return 0;
        unsigned T8W = (W + 7u) / 8u, T8H = (H + 7u) / 8u; size_t N8 = (size_t)T8W * T8H;
        unsigned cfg = *p++;
        unsigned ei = cfg >> 2, wf_first = (cfg >> 1) & 1u, use_ro = cfg & 1u;
        unsigned EP = (ei == 0 ? 2048u : 4096u);
        uint32_t n_sy = 0;
        if (use_ro) {
            const uint8_t *p0; size_t l0;
            if (!get_blob(&p, end, &p0, &l0) || !decode_bit_plane_u8(p0, l0, ws->u8_a, m, &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
            if (!get_vu(&p, end, &n_sy) || n_sy > m) return 0;
            if (n_sy) {
                const uint8_t *pd, *ex; size_t ld, exl;
                if (!get_blob(&p, end, &pd, &ld) || !get_blob(&p, end, &ex, &exl)) return 0;
                if (!decode_plane(pd, ld, ws->s2, n_sy, &ws->P[0], ws->tmp_b8)) return 0;
                sdelta_decode_array(ws->s2, n_sy, ex, exl, ws->d1);
            }
        }
        unsigned n_ns = m - n_sy;
        if (p >= end) return 0;
        unsigned sub_flag = *p++;
        if (sub_flag) {
            if (p >= end) return 0;
            unsigned nsb = *p++;
            unsigned pos = 0;
            for (unsigned sb = 0; sb < nsb; ++sb) {
                unsigned cnt = n_ns - pos < 4096u ? n_ns - pos : 4096u;
                const uint8_t *ps; size_t ls;
                if (!get_blob(&p, end, &ps, &ls)) return 0;
                if (!decode_plane(ps, ls, ws->s3 + pos, cnt, &ws->P[0], ws->tmp_b8)) return 0;
                pos += cnt;
            }
            if (pos != n_ns) return 0;
        } else {
            const uint8_t *ps; size_t ls;
            if (!get_blob(&p, end, &ps, &ls)) return 0;
            if (!decode_plane(ps, ls, ws->s3, n_ns, &ws->P[0], ws->tmp_b8)) return 0;
        }
        const uint8_t *p1, *p2; size_t l1, l2;
        if (!get_blob(&p, end, &p1, &l1) || !get_blob(&p, end, &p2, &l2) || p != end) return 0;
        if (!ctx_rans_init(p1, l1, &ws->CR1) || !ctx_rans_init(p2, l2, &ws->CR2)) return 0;

        unsigned S64W = (W + 63u) / 64u, S64H = (H + 63u) / 64u; size_t N64 = (size_t)S64W * S64H;
        uint64_t *m8_c = ws->m8_c, *m8_p = ws->m8_p, *m64_c = ws->m64_c, *m64_p = ws->m64_p;
        uint16_t *tc = ws->touch_c, *tp = ws->touch_p, *t64c = ws->touch64_c, *t64p = ws->touch64_p;
        memset(m8_c, 0, N8 * 8u); memset(m8_p, 0, N8 * 8u);
        memset(m64_c, 0, N64 * 8u); memset(m64_p, 0, N64 * 8u);
        unsigned ntc = 0, ntp = 0, n64c = 0, n64p = 0, isy = 0, ins = 0;
        uint16_t px = 0, py = 0;
        for (unsigned e0 = 0; e0 < m; e0 += EP) {
            if (e0) {
                for (unsigned k = 0; k < ntp; ++k) m8_p[tp[k]] = 0;
                uint64_t *tm = m8_p; m8_p = m8_c; m8_c = tm;
                uint16_t *tt = tp; tp = tc; tc = tt;
                ntp = ntc; ntc = 0;
                for (unsigned k = 0; k < n64p; ++k) m64_p[t64p[k]] = 0;
                tm = m64_p; m64_p = m64_c; m64_c = tm;
                tt = t64p; t64p = t64c; t64c = tt;
                n64p = n64c; n64c = 0;
            }
            unsigned e1 = e0 + EP < m ? e0 + EP : m;
            for (unsigned i = e0; i < e1; ++i) {
                unsigned x, y;
                if (use_ro && ws->u8_a[i]) {
                    if (isy >= n_sy) return 0;
                    x = (unsigned)((int)px + (int)ws->d1[isy++]);
                    y = py;
                } else {
                    if (ins >= n_ns) return 0;
                    unsigned id64 = ws->s3[ins++];
                    if (id64 >= N64) return 0;
                    unsigned sy64 = id64 / S64W, sx64 = id64 - sy64 * S64W;
                    uint64_t mh64 = m64_c[id64] | m64_p[id64];
                    uint64_t mw64 = dilate8x8_nbr(m64_c, sx64, sy64, S64W, S64H) | dilate8x8_nbr(m64_p, sx64, sy64, S64W, S64H);
                    unsigned c64 = POP8[__builtin_popcountll(mh64)];
                    unsigned t8loc = unrank64_wf(ctx_rans_get(&ws->CR1, c64), mh64, mw64, 0);
                    unsigned tx = (sx64 << 3) | (t8loc & 7u), ty = (sy64 << 3) | (t8loc >> 3);
                    size_t id8 = (size_t)ty * T8W + tx;
                    if (id8 >= N8) return 0;
                    uint64_t mh8 = m8_c[id8] | m8_p[id8];
                    uint64_t mw8 = dilate8x8_nbr(m8_c, tx, ty, T8W, T8H) | dilate8x8_nbr(m8_p, tx, ty, T8W, T8H);
                    uint64_t m0 = wf_first ? (mw8 & ~mh8) : mh8;
                    unsigned c8 = POP8[__builtin_popcountll(m0)];
                    unsigned p8 = unrank64_wf(ctx_rans_get(&ws->CR2, c8), mh8, mw8, wf_first);
                    x = (tx << 3) | (p8 & 7u);
                    y = (ty << 3) | (p8 >> 3);
                }
                ws->x_a[i] = px = (uint16_t)x; ws->y_a[i] = py = (uint16_t)y;
                unsigned sx = x >> 6, sy64 = y >> 6; size_t id64 = (size_t)sy64 * S64W + sx;
                unsigned t8loc = (((y >> 3) & 7u) << 3) | ((x >> 3) & 7u);
                size_t id8 = (size_t)(y >> 3) * T8W + (x >> 3);
                if (id64 < N64) { t64c[n64c] = (uint16_t)id64; n64c += (m64_c[id64] == 0); m64_c[id64] |= 1ULL << t8loc; }
                if (id8 < N8) { tc[ntc] = (uint16_t)id8; ntc += (m8_c[id8] == 0); m8_c[id8] |= 1ULL << (((y & 7u) << 3) | (x & 7u)); }
            }
        }
        return isy == n_sy && ins == n_ns;
    }
    return 0;
}

static size_t encode_pol_section(uint8_t *out, const Event *tok, unsigned m, uint32_t W, uint32_t H, int level, uint8_t *chosen_mode) {
    uint16_t *pv = calloc((size_t)m + 1u, 2u);
    uint16_t *e0 = malloc((size_t)m * 2u), *e1 = malloc((size_t)m * 2u), *e2 = malloc((size_t)m * 2u);
    uint8_t *pl = malloc((size_t)m * 2u + 16384u);
    uint8_t *cand = malloc((size_t)m * 2u + 32768u);
    uint8_t *best_b = malloc((size_t)m * 2u + 32768u);
    if (!pv || !e0 || !e1 || !e2 || !pl || !cand || !best_b) abort();

    for (unsigned i = 0; i < m; ++i) pv[i] = (uint16_t)tok[i].p;
    size_t best_len = encode_plane_lv(best_b, pv, m, 0, level);
    *chosen_mode = POL_PLAIN;

    {
        unsigned n0 = 0, n1 = 0, n2 = 0, pp = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned p = pv[i];
            unsigned same = (i > 0 && tok[i].t == tok[i - 1].t && tok[i].y == tok[i - 1].y);
            unsigned gt = (i > 0 && tok[i].x > tok[i - 1].x);
            unsigned f = p ^ pp;
            if (!same) e0[n0++] = (uint16_t)f;
            else if (!gt) e1[n1++] = (uint16_t)f;
            else e2[n2++] = (uint16_t)f;
            pp = p;
        }
        size_t cat = 0;
        cat += put_vu(cand + cat, n0);
        cat += put_vu(cand + cat, n1);
        cat += put_vu(cand + cat, n2);
        if (n0) { size_t l = encode_plane_lv(pl, e0, n0, 0, level); cat += put_blob(cand + cat, pl, l); }
        if (n1) { size_t l = encode_plane_lv(pl, e1, n1, 0, level); cat += put_blob(cand + cat, pl, l); }
        if (n2) { size_t l = encode_plane_lv(pl, e2, n2, 0, level); cat += put_blob(cand + cat, pl, l); }
        if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = POL_ROW_PDEP; }
    }

    {
        uint8_t *tbl = malloc((size_t)W * H);
        if (!tbl) abort();
        size_t row_bonus = (level == 0 && *chosen_mode == POL_ROW_PDEP) ? (size_t)(m / 128u) : 0u;
        for (unsigned sh = 0; sh <= 2u; ++sh) {
            unsigned cw = (W + (1u << sh) - 1u) >> sh, ch = (H + (1u << sh) - 1u) >> sh;
            size_t csz = (size_t)cw * ch;
            size_t sh_pen = (level == 0 && sh == 0u && csz > 100000u) ? (size_t)(m / 64u) : 0u;
            for (unsigned fl = 0; fl < 2u; ++fl) {
                for (unsigned use_ro = 0; use_ro < 2u; ++use_ro) {
                    memset(tbl, 0, csz);
                    unsigned nu = 0, ns = 0, pp = 0;
                    for (unsigned i = 0; i < m; ++i) {
                        size_t idx = (size_t)(tok[i].y >> sh) * cw + (tok[i].x >> sh);
                        uint8_t v = tbl[idx];
                        unsigned seen = v >> 1;
                        unsigned sr = use_ro && (i > 0 && tok[i].t == tok[i - 1].t && tok[i].y == tok[i - 1].y);
                        unsigned pred = sr ? pp : (v & 1u);
                        unsigned p = pv[i];
                        unsigned e = p ^ pred;
                        e2[i] = (uint16_t)e;
                        if (level >= 1 && !use_ro) {
                            if (seen) e1[ns++] = (uint16_t)e;
                            else e0[nu++] = (uint16_t)e;
                        }
                        tbl[idx] = (uint8_t)(2u | (p ^ fl));
                        pp = p;
                    }
                    {
                        size_t cat = 0;
                        cand[cat++] = (uint8_t)((use_ro << 3) | (sh << 1) | fl);
                        cat += put_vu(cand + cat, 0u);
                        cat += put_vu(cand + cat, m);
                        size_t l = encode_plane_lv(pl, e2, m, 0, level); cat += put_blob(cand + cat, pl, l);
                        size_t pen = sh_pen + ((*chosen_mode == POL_ROW_PDEP) ? row_bonus : 0u);
                        if (cat + pen < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = POL_CELL_2CTX; }
                    }
                    if (level >= 1 && !use_ro) {
                        size_t cat = 0;
                        cand[cat++] = (uint8_t)((sh << 1) | fl);
                        cat += put_vu(cand + cat, nu);
                        cat += put_vu(cand + cat, ns);
                        if (nu) { size_t l = encode_plane(pl, e0, nu, 0); cat += put_blob(cand + cat, pl, l); }
                        if (ns) { size_t l = encode_plane(pl, e1, ns, 0); cat += put_blob(cand + cat, pl, l); }
                        if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = POL_CELL_2CTX; }
                    }
                }
            }
        }
        free(tbl);
    }


    {
        uint8_t *tbl = malloc((size_t)W * H);
        uint16_t *eb[4];
        for (int k = 0; k < 4; ++k) eb[k] = malloc((size_t)m * 2u);
        if (!tbl) abort();
        for (unsigned sh = 0; sh <= 2u; ++sh) {
            unsigned cw = (W + (1u << sh) - 1u) >> sh, ch = (H + (1u << sh) - 1u) >> sh;
            size_t csz = (size_t)cw * ch;
            for (unsigned use_ro = 0; use_ro < 2u; ++use_ro) {
                for (unsigned use_dup = 0; use_dup <= use_ro; ++use_dup) {
                    for (unsigned fl = 0; fl < 2u; ++fl) {
                        memset(tbl, 0, csz);
                        unsigned cnt[4] = {0};
                        uint16_t lx = 0, ly = 0; uint64_t lt = tok[0].t; unsigned lp = 0;
                        for (unsigned i = 0; i < m; ++i) {
                            unsigned x = tok[i].x, y = tok[i].y, p = pv[i]; uint64_t t = tok[i].t;
                            size_t idx = (size_t)(y >> sh) * cw + (x >> sh);
                            unsigned v = tbl[idx];
                            unsigned seen = v >> 1;
                            unsigned dt0 = (i > 0 && t == lt);
                            unsigned ro = dt0 && (y == ly);
                            unsigned dup = ro && (x == lx);
                            unsigned c0;
                            if (!use_ro) c0 = (dt0 << 1) | seen;
                            else if (!use_dup) c0 = (ro << 1) | seen;
                            else c0 = ro ? (2u + dup) : seen;
                            unsigned pred = ro ? lp : (v & 1u);
                            eb[c0][cnt[c0]++] = (uint16_t)(p ^ pred);
                            tbl[idx] = (uint8_t)(2u | (p ^ fl));
                            lx = (uint16_t)x; ly = (uint16_t)y; lt = t; lp = p;
                        }
                        size_t cat = 0;
                        cand[cat++] = (uint8_t)((use_dup << 4) | (use_ro << 3) | (sh << 1) | fl);
                        for (int k = 0; k < 4; ++k) {
                            cat += put_vu(cand + cat, cnt[k]);
                            if (cnt[k]) {
                                size_t l = encode_plane_lv(pl, eb[k], cnt[k], 0, level);
                                cat += put_blob(cand + cat, pl, l);
                            }
                        }
                        size_t pen = (level == 0 && sh == 0u && csz > 100000u) ? (size_t)(m / 32u) : ((level == 0 && *chosen_mode == POL_ROW_PDEP) ? (size_t)(m / 96u) : 0u);
                        if (cat + pen < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = POL_CELL_XYT; }
                    }
                }
            }
        }
        for (int k = 0; k < 4; ++k) free(eb[k]);
        free(tbl);
    }
    if (level >= 1 && m >= 256u && H <= 1024u && W <= 2048u) {
        unsigned stride = W + 2u;
        uint32_t *psurf = calloc((size_t)(H + 2u) * stride, sizeof(uint32_t));
        uint8_t *p_bit = malloc(m), *p_ctx = malloc(m);
        if (!psurf || !p_bit || !p_ctx) abort();
        uint16_t lx = 0, ly = 0; uint8_t lp = 0; uint64_t lt = tok[0].t;
        for (unsigned i = 0; i < m; ++i) {
            unsigned x = tok[i].x, y = tok[i].y, p = pv[i]; uint64_t t = tok[i].t;
            unsigned dt0 = (i > 0 && t == lt), sy = (i > 0 && y == ly);
            uint32_t t30 = (uint32_t)((t >> 2) & 0x3fffffffu); if (t30 == 0u) t30 = 1u;
            uint32_t *cp = psurf + (size_t)(y + 1u) * stride + (x + 1u);
            uint32_t v = *cp;
            unsigned rb = (dt0 && sy && x == lx) ? 3u : ((dt0 && sy && x > lx && x <= lx + 12u) ? 2u : ((dt0 && sy) ? 1u : 0u));
            uint32_t self_a = v ? ((t30 - (v & 0x3fffffffu)) & 0x3fffffffu) : 0xffffffffu;
            unsigned self_p = v ? ((v >> 30) & 1u) : 2u;
            unsigned self_fl = v ? ((v >> 31) & 1u) : 0u;
            uint32_t nb[8] = {
                cp[-1], cp[1], cp[-(int)stride], cp[(int)stride],
                cp[-(int)stride - 1], cp[-(int)stride + 1], cp[(int)stride - 1], cp[(int)stride + 1]
            };
            uint32_t best_na = 0xffffffffu; unsigned best_np = 2u; int nv = 0;
            for (int q = 0; q < 8; ++q) {
                uint32_t nv32 = nb[q];
                uint32_t a = nv32 ? ((t30 - (nv32 & 0x3fffffffu)) & 0x3fffffffu) : 0xffffffffu;
                unsigned np = (nv32 >> 30) & 1u;
                unsigned better = (a < best_na);
                best_na = better ? a : best_na;
                best_np = better ? np : best_np;
                nv += (a < 8192u) ? (np ? 1 : -1) : 0;
            }
            unsigned pa = 0;
            if (self_p < 2u) {
                unsigned ab = (self_a < 128u) ? 0u : (self_a < 2048u ? 1u : 2u);
                pa = 1u + (self_p << 2) + (ab < 2u ? (ab * 2u + self_fl) : 3u);
                if (pa > 8u) pa = 8u;
            }
            unsigned np_st = (best_np == 2u) ? 0u : ((best_na < 512u ? 1u : 3u) + best_np);
            unsigned nv3 = (nv < 0) ? 0u : (nv == 0 ? 1u : 2u);
            unsigned c0;
            if (rb >= 2u) {
                c0 = 104u + ((rb - 2u) * 12u) + (lp * 6u) + (self_p * 2u) + self_fl;
                if (c0 >= 128u) c0 = 127u;
            } else {
                unsigned tie = (nv3 != 1u) ? (nv3 == 2u ? 1u : 0u) : lp;
                c0 = (pa * 5u + np_st) * 2u + tie;
                if (rb == 1u && c0 < 90u) c0 = 90u + (pa > 6u ? 6u : pa) * 2u + lp;
                if (c0 >= 104u) c0 = 103u;
            }
            p_bit[i] = (uint8_t)p;
            p_ctx[i] = (uint8_t)c0;
            unsigned fl = v ? (((v >> 30) & 1u) != p) : 0u;
            *cp = t30 | (p << 30) | (fl << 31);
            lx = (uint16_t)x; ly = (uint16_t)y; lp = (uint8_t)p; lt = t;
        }
        size_t cat = encode_bin_q8(cand, p_bit, p_ctx, m, 128u, level, pl);
        if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = POL_Q8_P128; }
        free(psurf); free(p_bit); free(p_ctx);
    }

    if (level >= 99) {
        unsigned stride = W + 2u;
        uint8_t *psurf = calloc((size_t)(H + 2u) * stride, 1u);
        uint8_t *ebits = malloc(m), *ctx_a = malloc(m);
        uint64_t tspan = tok[m - 1].t - tok[0].t;
        unsigned tsh = 0;
        while ((tspan >> tsh) > 28ULL) ++tsh;
        uint16_t px = 0, py = 0; unsigned pp = 0; uint64_t pt = tok[0].t, t0 = tok[0].t;
        for (unsigned i = 0; i < m; ++i) {
            unsigned x = tok[i].x, y = tok[i].y, p = pv[i]; uint64_t t = tok[i].t;
            unsigned dt0 = (i > 0 && t == pt), sy = (i > 0 && y == py);
            uint8_t ct = (uint8_t)(((t - t0) >> tsh) + 1u);
            unsigned bp = 0;
            unsigned c = pol_ctx64_padded(psurf, stride, x, y, ct, dt0, sy, px, pp, &bp);
            ctx_a[i] = (uint8_t)c;
            ebits[i] = (uint8_t)(p ^ bp);
            uint8_t *cp = psurf + (size_t)(y + 1u) * stride + (x + 1u);
            uint8_t old = *cp;
            unsigned fl = old ? (((old >> 5) & 1u) != p) : 0u;
            *cp = (uint8_t)(ct | (p << 5) | (fl << 6));
            px = (uint16_t)x; py = (uint16_t)y; pp = p; pt = t;
        }
        cand[0] = (uint8_t)tsh;
        size_t l = encode_bin_rans(cand + 1, ebits, ctx_a, m, 64u);
        if (1u + l < best_len) { best_len = 1u + l; memcpy(best_b, cand, best_len); *chosen_mode = POL_BIN64; }
        free(psurf); free(ebits); free(ctx_a);
    }

    memcpy(out, best_b, best_len);
    free(pv); free(e0); free(e1); free(e2); free(pl); free(cand); free(best_b);
    return best_len;
}

static int decode_pol_section(const uint8_t *in, size_t len, uint8_t mode, uint32_t W, uint32_t H, unsigned m, DecWS *ws, Event *fused_out) {
    if (mode == POL_PLAIN) {
        if (!decode_bit_plane_u8(in, len, ws->u8_a, m, &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
        if (fused_out) pack_ev16_u8p(ws->x_a, ws->y_a, ws->u8_a, ws->t_a, m, fused_out);
        else for (unsigned i = 0; i < m; ++i) ws->p_a[i] = ws->u8_a[i];
        return 1;
    }
    if (mode == POL_ROW_PDEP) {
        const uint8_t *p = in, *end = in + len;
        uint32_t n0, n1, n2;
        if (!get_vu(&p, end, &n0) || !get_vu(&p, end, &n1) || !get_vu(&p, end, &n2) || n0 + n1 + n2 != m) return 0;
        if (n0) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u64(b, l, ws->b64_0, n0, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
        if (n1) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u64(b, l, ws->b64_1, n1, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
        if (n2) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u64(b, l, ws->b64_2, n2, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
        if (p != end) return 0;
        unsigned p0 = 0, p1 = 0, p2 = 0;
        uint64_t carry = 0;
        for (unsigned i0 = 0; i0 < m; i0 += 64u) {
            unsigned cnt = m - i0 < 64u ? m - i0 : 64u;
            uint64_t S = 0, G = 0, valid = cnt == 64u ? ~0ULL : (1ULL << cnt) - 1ULL;
#if OES6_AVX512
            if (i0 > 0 && cnt == 64u) {
                uint32_t ylo = (uint32_t)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(ws->y_a + i0), _mm512_loadu_si512(ws->y_a + i0 - 1u));
                uint32_t yhi = (uint32_t)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(ws->y_a + i0 + 32u), _mm512_loadu_si512(ws->y_a + i0 + 31u));
                uint64_t Yeq = (uint64_t)ylo | ((uint64_t)yhi << 32);
                uint32_t glo = (uint32_t)_mm512_cmpgt_epu16_mask(_mm512_loadu_si512(ws->x_a + i0), _mm512_loadu_si512(ws->x_a + i0 - 1u));
                uint32_t ghi = (uint32_t)_mm512_cmpgt_epu16_mask(_mm512_loadu_si512(ws->x_a + i0 + 32u), _mm512_loadu_si512(ws->x_a + i0 + 31u));
                G = (uint64_t)glo | ((uint64_t)ghi << 32);
                uint64_t Teq = 0;
                for (unsigned q = 0; q < 8u; ++q) {
                    __mmask8 tm = _mm512_cmpeq_epi64_mask(_mm512_loadu_si512(ws->t_a + i0 + q * 8u), _mm512_loadu_si512(ws->t_a + i0 + q * 8u - 1u));
                    Teq |= (uint64_t)tm << (q * 8u);
                }
                S = Teq & Yeq;
            } else
#endif
            for (unsigned k = 0; k < cnt; ++k) {
                unsigned i = i0 + k;
                uint64_t s = (i > 0) && (ws->t_a[i] == ws->t_a[i - 1]) && (ws->y_a[i] == ws->y_a[i - 1]);
                uint64_t g = (i > 0) && (ws->x_a[i] > ws->x_a[i - 1]);
                S |= s << k;
                G |= g << k;
            }
            uint64_t m0 = ~S & valid, m1 = S & ~G, m2 = S & G;
            unsigned k0 = (unsigned)__builtin_popcountll(m0);
            unsigned k1 = (unsigned)__builtin_popcountll(m1);
            unsigned k2 = (unsigned)__builtin_popcountll(m2);
            if (p0 + k0 > n0 || p1 + k1 > n1 || p2 + k2 > n2) return 0;
            uint64_t f = deposit_u64(take_bits_u64(ws->b64_0, p0, k0), m0)
                       | deposit_u64(take_bits_u64(ws->b64_1, p1, k1), m1)
                       | deposit_u64(take_bits_u64(ws->b64_2, p2, k2), m2);
            p0 += k0; p1 += k1; p2 += k2;
            f ^= f << 1; f ^= f << 2; f ^= f << 4; f ^= f << 8; f ^= f << 16; f ^= f << 32;
            f ^= -carry;
            carry = (f >> 63) & 1ULL;
#if OES6_AVX512
            if (cnt == 64u) _mm512_storeu_si512(ws->u8_a + i0, _mm512_maskz_mov_epi8((__mmask64)f, _mm512_set1_epi8(1)));
            else
#endif
            for (unsigned k = 0; k < cnt; ++k) ws->u8_a[i0 + k] = (uint8_t)((f >> k) & 1ULL);
        }
        if (fused_out) pack_ev16_u8p(ws->x_a, ws->y_a, ws->u8_a, ws->t_a, m, fused_out);
        else for (unsigned i = 0; i < m; ++i) ws->p_a[i] = ws->u8_a[i];
        return p0 == n0 && p1 == n1 && p2 == n2;
    }
    if (mode == POL_CELL_2CTX) {
        const uint8_t *p = in, *end = in + len;
        if (p >= end) return 0;
        unsigned cfg = *p++;
        unsigned use_ro = (cfg >> 3) & 1u, sh = (cfg >> 1) & 3u, fl = cfg & 1u;
        if (sh > 2u) return 0;
        uint32_t nu, ns;
        if (!get_vu(&p, end, &nu) || !get_vu(&p, end, &ns) || nu + ns != m) return 0;
        if (nu) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u8(b, l, ws->u8_a, nu, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
        if (ns) { const uint8_t *b; size_t l; if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u8(b, l, ws->u8_b, ns, &ws->P[0], ws->tmp_b8, ws->s1)) return 0; }
        if (p != end) return 0;
        ws->u8_a[nu] = 0; ws->u8_b[ns] = 0;
        unsigned cw = (W + (1u << sh) - 1u) >> sh, ch = (H + (1u << sh) - 1u) >> sh;
        uint8_t *tbl = ws->cell_buf;
        memset(tbl, 0, (size_t)cw * ch);
        unsigned pu = 0, ps = 0;
        const uint8_t *eu = ws->u8_a, *es = ws->u8_b;
        const uint16_t *xa = ws->x_a, *ya = ws->y_a;
        const uint64_t *ta = ws->t_a;
        if (nu == 0u) {
            uint8_t *dstp = ws->u8_a;
            if (!use_ro) {
                if (sh == 2u) {
                    for (unsigned i = 0; i < m; ++i) {
                        size_t idx = (size_t)(ya[i] >> 2) * cw + (xa[i] >> 2);
                        uint8_t pv = (uint8_t)(tbl[idx] ^ es[i]);
                        tbl[idx] = (uint8_t)(pv ^ fl);
                        dstp[i] = pv;
                    }
                } else if (sh == 1u) {
                    for (unsigned i = 0; i < m; ++i) {
                        size_t idx = (size_t)(ya[i] >> 1) * cw + (xa[i] >> 1);
                        uint8_t pv = (uint8_t)(tbl[idx] ^ es[i]);
                        tbl[idx] = (uint8_t)(pv ^ fl);
                        dstp[i] = pv;
                    }
                } else {
                    for (unsigned i = 0; i < m; ++i) {
                        size_t idx = (size_t)ya[i] * cw + xa[i];
                        uint8_t pv = (uint8_t)(tbl[idx] ^ es[i]);
                        tbl[idx] = (uint8_t)(pv ^ fl);
                        dstp[i] = pv;
                    }
                }
            } else {
                uint8_t pp = 0;
                uint64_t pt = ta[0];
                uint16_t py = ya[0];
                for (unsigned i = 0; i < m; ++i) {
                    unsigned x = xa[i], y = ya[i];
                    uint64_t t = ta[i];
                    size_t idx = (size_t)(y >> sh) * cw + (x >> sh);
                    unsigned sr = (i > 0) & (t == pt) & (y == py);
                    uint8_t pv = (uint8_t)((sr ? pp : tbl[idx]) ^ es[i]);
                    tbl[idx] = (uint8_t)(pv ^ fl);
                    pp = pv; pt = t; py = (uint16_t)y;
                    dstp[i] = pv;
                }
            }
            if (fused_out) pack_ev16_u8p(xa, ya, dstp, ta, m, fused_out);
            else for (unsigned i = 0; i < m; ++i) ws->p_a[i] = dstp[i];
            return 1;
        }
        uint8_t *dstp = (uint8_t *)ws->s4;
        for (unsigned i = 0; i < m; ++i) {
            size_t idx = (size_t)(ya[i] >> sh) * cw + (xa[i] >> sh);
            uint8_t v = tbl[idx];
            unsigned s = v >> 1;
            unsigned e = s ? es[ps] : eu[pu];
            ps += s; pu += (s ^ 1u);
            unsigned pv = (v & 1u) ^ e;
            tbl[idx] = (uint8_t)(2u | (pv ^ fl));
            dstp[i] = (uint8_t)pv;
        }
        if (fused_out) pack_ev16_u8p(xa, ya, dstp, ta, m, fused_out);
        else for (unsigned i = 0; i < m; ++i) ws->p_a[i] = dstp[i];
        return pu == nu && ps == ns;
    }
    if (mode == POL_Q8_P128) {
        if (H > 1024u || W > 2048u) return 0;
        const uint8_t *p = in, *end = in + len;
        uint8_t qmap[128];
        uint8_t *eb[8] = { ws->u8_a, ws->u8_b, ws->u8_c, ws->u8_d, ws->u8_e, ws->u8_f, ws->u8_g, ws->u8_h };
        uint32_t cnt[8], pos[8] = {0};
        if (!decode_bin_q8(&p, end, m, 128u, qmap, eb, cnt, ws) || p != end) return 0;
        unsigned stride = W + 2u;
        uint32_t *psurf = ws->psurf32;
        uint8_t *dstp = (uint8_t *)ws->s4;
        const uint16_t *xa = ws->x_a, *ya = ws->y_a;
        const uint64_t *ta = ws->t_a;
        uint16_t lx = 0, ly = 0; uint8_t lp = 0; uint64_t lt = ta[0];
        int ok_p = 1;
        for (unsigned i = 0; i < m; ++i) {
            unsigned x = xa[i], y = ya[i]; uint64_t t = ta[i];
            unsigned dt0 = (i > 0 && t == lt), sy = (i > 0 && y == ly);
            uint32_t t30 = (uint32_t)((t >> 2) & 0x3fffffffu); if (t30 == 0u) t30 = 1u;
            uint32_t *cp = psurf + (size_t)(y + 1u) * stride + (x + 1u);
            uint32_t v = *cp;
            unsigned rb = (dt0 && sy && x == lx) ? 3u : ((dt0 && sy && x > lx && x <= lx + 12u) ? 2u : ((dt0 && sy) ? 1u : 0u));
            uint32_t self_a = v ? ((t30 - (v & 0x3fffffffu)) & 0x3fffffffu) : 0xffffffffu;
            unsigned self_p = v ? ((v >> 30) & 1u) : 2u;
            unsigned self_fl = v ? ((v >> 31) & 1u) : 0u;
            uint32_t nb[8] = {
                cp[-1], cp[1], cp[-(int)stride], cp[(int)stride],
                cp[-(int)stride - 1], cp[-(int)stride + 1], cp[(int)stride - 1], cp[(int)stride + 1]
            };
            uint32_t best_na = 0xffffffffu; unsigned best_np = 2u; int nv = 0;
            for (int q = 0; q < 8; ++q) {
                uint32_t nv32 = nb[q];
                uint32_t a = nv32 ? ((t30 - (nv32 & 0x3fffffffu)) & 0x3fffffffu) : 0xffffffffu;
                unsigned np = (nv32 >> 30) & 1u;
                unsigned better = (a < best_na);
                best_na = better ? a : best_na;
                best_np = better ? np : best_np;
                nv += (a < 8192u) ? (np ? 1 : -1) : 0;
            }
            unsigned pa = 0;
            if (self_p < 2u) {
                unsigned ab = (self_a < 128u) ? 0u : (self_a < 2048u ? 1u : 2u);
                pa = 1u + (self_p << 2) + (ab < 2u ? (ab * 2u + self_fl) : 3u);
                if (pa > 8u) pa = 8u;
            }
            unsigned np_st = (best_np == 2u) ? 0u : ((best_na < 512u ? 1u : 3u) + best_np);
            unsigned nv3 = (nv < 0) ? 0u : (nv == 0 ? 1u : 2u);
            unsigned c0;
            if (rb >= 2u) {
                c0 = 104u + ((rb - 2u) * 12u) + (lp * 6u) + (self_p * 2u) + self_fl;
                if (c0 >= 128u) c0 = 127u;
            } else {
                unsigned tie = (nv3 != 1u) ? (nv3 == 2u ? 1u : 0u) : lp;
                c0 = (pa * 5u + np_st) * 2u + tie;
                if (rb == 1u && c0 < 90u) c0 = 90u + (pa > 6u ? 6u : pa) * 2u + lp;
                if (c0 >= 104u) c0 = 103u;
            }
            unsigned qm = qmap[c0], hb = qm & 7u;
            if (pos[hb] >= cnt[hb]) { ok_p = 0; break; }
            unsigned pv = (qm >> 3) ^ eb[hb][pos[hb]++];
            unsigned fl = v ? (((v >> 30) & 1u) != pv) : 0u;
            *cp = t30 | (pv << 30) | (fl << 31);
            lx = (uint16_t)x; ly = (uint16_t)y; lp = (uint8_t)pv; lt = t;
            dstp[i] = (uint8_t)pv;
        }
        for (unsigned i = 0; i < m; ++i) psurf[(size_t)(ya[i] + 1u) * stride + (xa[i] + 1u)] = 0u;
        if (!ok_p) return 0;
        for (unsigned b = 0; b < 8u; ++b) if (pos[b] != cnt[b]) return 0;
        if (fused_out) pack_ev16_u8p(xa, ya, dstp, ta, m, fused_out);
        else for (unsigned i = 0; i < m; ++i) ws->p_a[i] = dstp[i];
        return 1;
    }
    if (mode == POL_CELL_XYT) {
        const uint8_t *p = in, *end = in + len;
        if (p >= end) return 0;
        unsigned cfg = *p++;
        unsigned use_dup = (cfg >> 4) & 1u, use_ro = (cfg >> 3) & 1u, sh = (cfg >> 1) & 3u, fl = cfg & 1u;
        if (sh > 2u) return 0;
        uint32_t cnt[4] = {0}, acc = 0;
        uint8_t *eb[4] = { ws->u8_a, ws->u8_b, ws->u8_c, ws->u8_d };
        for (int k = 0; k < 4; ++k) {
            if (!get_vu(&p, end, &cnt[k]) || cnt[k] > m - acc) return 0;
            acc += cnt[k];
            if (cnt[k]) {
                const uint8_t *b; size_t l;
                if (!get_blob(&p, end, &b, &l) || !decode_bit_plane_u8(b, l, eb[k], cnt[k], &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
            }
            eb[k][cnt[k]] = 0;
        }
        if (acc != m || p != end) return 0;
        unsigned cw = (W + (1u << sh) - 1u) >> sh, ch = (H + (1u << sh) - 1u) >> sh;
        uint8_t *tbl = ws->cell_buf;
        memset(tbl, 0, (size_t)cw * ch);
        unsigned pos[4] = {0};
        uint8_t *dstp = (uint8_t *)ws->s4;
        const uint16_t *xa = ws->x_a, *ya = ws->y_a;
        const uint64_t *ta = ws->t_a;
        uint16_t lx = 0, ly = 0; uint64_t lt = ta[0]; unsigned lp = 0;
        if (!use_ro) {
            for (unsigned i = 0; i < m; ++i) {
                unsigned x = xa[i], y = ya[i]; uint64_t t = ta[i];
                size_t idx = (size_t)(y >> sh) * cw + (x >> sh);
                unsigned v = tbl[idx];
                unsigned dt0 = (i > 0) & (t == lt);
                unsigned c0 = (dt0 << 1) | (v >> 1);
                unsigned pv = (v & 1u) ^ eb[c0][pos[c0]++];
                tbl[idx] = (uint8_t)(2u | (pv ^ fl));
                lt = t;
                dstp[i] = (uint8_t)pv;
            }
        } else if (!use_dup) {
            for (unsigned i = 0; i < m; ++i) {
                unsigned x = xa[i], y = ya[i]; uint64_t t = ta[i];
                size_t idx = (size_t)(y >> sh) * cw + (x >> sh);
                unsigned v = tbl[idx];
                unsigned ro = (i > 0) & (t == lt) & (y == ly);
                unsigned c0 = (ro << 1) | (v >> 1);
                unsigned pred = ro ? lp : (v & 1u);
                unsigned pv = pred ^ eb[c0][pos[c0]++];
                tbl[idx] = (uint8_t)(2u | (pv ^ fl));
                ly = (uint16_t)y; lt = t; lp = pv;
                dstp[i] = (uint8_t)pv;
            }
        } else {
            for (unsigned i = 0; i < m; ++i) {
                unsigned x = xa[i], y = ya[i]; uint64_t t = ta[i];
                size_t idx = (size_t)(y >> sh) * cw + (x >> sh);
                unsigned v = tbl[idx];
                unsigned ro = (i > 0) & (t == lt) & (y == ly);
                unsigned dup = ro & (x == lx);
                unsigned c0 = ro ? (2u + dup) : (v >> 1);
                unsigned pred = ro ? lp : (v & 1u);
                unsigned pv = pred ^ eb[c0][pos[c0]++];
                tbl[idx] = (uint8_t)(2u | (pv ^ fl));
                lx = (uint16_t)x; ly = (uint16_t)y; lt = t; lp = pv;
                dstp[i] = (uint8_t)pv;
            }
        }
        if (pos[0] != cnt[0] || pos[1] != cnt[1] || pos[2] != cnt[2] || pos[3] != cnt[3]) return 0;
        if (fused_out) pack_ev16_u8p(xa, ya, dstp, ta, m, fused_out);
        else for (unsigned i = 0; i < m; ++i) ws->p_a[i] = dstp[i];
        return 1;
    }

    if (mode == POL_BIN64) {
        if (len < 2u) return 0;
        unsigned tsh = in[0];
        if (!bin_rans_init(in + 1, len - 1u, &ws->BR)) return 0;
        unsigned stride = W + 2u;
        uint8_t *psurf = ws->psurf1;
        memset(psurf, 0, (size_t)(H + 2u) * stride);
        uint16_t px = 0, py = 0; unsigned pp = 0; uint64_t pt = ws->t_a[0], t0 = ws->t_a[0];
        for (unsigned i = 0; i < m; ++i) {
            unsigned x = ws->x_a[i], y = ws->y_a[i]; uint64_t t = ws->t_a[i];
            unsigned dt0 = (i > 0 && t == pt), sy = (i > 0 && y == py);
            uint8_t ct = (uint8_t)(((t - t0) >> tsh) + 1u);
            unsigned bp = 0;
            unsigned c = pol_ctx64_padded(psurf, stride, x, y, ct, dt0, sy, px, pp, &bp);
            unsigned pv = bp ^ bin_rans_get(&ws->BR, c);
            uint8_t *cp = psurf + (size_t)(y + 1u) * stride + (x + 1u);
            uint8_t old = *cp;
            unsigned fl = old ? (((old >> 5) & 1u) != pv) : 0u;
            *cp = (uint8_t)(ct | (pv << 5) | (fl << 6));
            px = (uint16_t)x; py = (uint16_t)y; pp = pv; pt = t;
            if (fused_out) fused_out[i] = (Event){(uint16_t)x, (uint16_t)y, (int16_t)pv, 0, t};
            else ws->p_a[i] = (uint16_t)pv;
        }
        return 1;
    }
    return 0;
}

static size_t encode_packet_with_tok(uint8_t *out, const Event *in, unsigned n, uint32_t W, uint32_t H, uint8_t tok_mode, int level,
                                     uint8_t *o_dtm, uint8_t *o_spm, uint8_t *o_pom,
                                     size_t *o_tokl, size_t *o_dtl, size_t *o_spl, size_t *o_pol, size_t *o_hdr) {
    Event *tok = malloc((size_t)n * sizeof(Event));
    uint16_t *aux1 = malloc((size_t)n * 2u), *aux2 = malloc((size_t)n * 2u);
    uint8_t *tok_buf = malloc((size_t)n * 3u + 16384u);
    if (!tok || !aux1 || !aux2 || !tok_buf) abort();
    unsigned m = n;
    size_t tok_len = 0;

    if (tok_mode == TOK_VEC12) {
        m = 0; unsigned n_vec = 0, i = 0;
        while (i < n) {
            uint64_t t0 = in[i].t; uint16_t y0 = in[i].y, x0 = in[i].x, px = x0; int16_t p0 = in[i].p;
            unsigned j = i + 1u;
            uint16_t mask = 0;
            while (j < n && in[j].t == t0 && in[j].y == y0 && in[j].p == p0 && in[j].x > px && in[j].x <= x0 + 12u) {
                mask |= (uint16_t)(1u << (in[j].x - x0 - 1u));
                px = in[j].x; ++j;
            }
            tok[m] = in[i];
            if (mask) { aux1[m] = 1; aux2[n_vec++] = mask; } else aux1[m] = 0;
            ++m; i = j;
        }
        uint8_t *pl = malloc((size_t)m * 2u + 16384u);
        size_t at = 0;
        size_t l1 = encode_plane_lv(pl, aux1, m, 0, level); at += put_blob(tok_buf + at, pl, l1);
        at += put_vu(tok_buf + at, n_vec);
        if (n_vec) { size_t l2 = encode_plane_lv(pl, aux2, n_vec, 0, level); at += put_blob(tok_buf + at, pl, l2); }
        tok_len = at;
        free(pl);
    } else if (tok_mode == TOK_DUP) {
        m = 0; unsigned i = 0, n_dup = 0;
        while (i < n) {
            unsigned run = 0;
            while (i + 1u + run < n && run < 255u &&
                   in[i + 1u + run].t == in[i].t && in[i + 1u + run].y == in[i].y &&
                   in[i + 1u + run].x == in[i].x && in[i + 1u + run].p == in[i].p) ++run;
            tok[m] = in[i];
            if (run) { aux1[m] = 1; aux2[n_dup++] = (uint16_t)(run - 1u); } else aux1[m] = 0;
            ++m; i += 1u + run;
        }
        uint8_t *pl = malloc((size_t)m * 2u + 16384u);
        size_t at = 0;
        size_t l1 = encode_plane_lv(pl, aux1, m, 0, level); at += put_blob(tok_buf + at, pl, l1);
        at += put_vu(tok_buf + at, n_dup);
        if (n_dup) { size_t l2 = encode_plane_lv(pl, aux2, n_dup, 0, level); at += put_blob(tok_buf + at, pl, l2); }
        tok_len = at;
        free(pl);
    } else {
        memcpy(tok, in, (size_t)n * sizeof(Event));
    }

    uint8_t *dt_b = malloc((size_t)m * 10u + 32768u);
    uint8_t *sp_b = malloc((size_t)m * 8u + 65536u);
    uint8_t *po_b = malloc((size_t)m * 2u + 32768u);
    uint8_t dtm = 0, spm = 0, pom = 0;
    size_t dtl = encode_dt_section(dt_b, tok, m, level, &dtm);
    size_t spl = encode_spatial_section(sp_b, tok, m, W, H, level, &spm);
    size_t pol = encode_pol_section(po_b, tok, m, W, H, level, &pom);

    size_t at = 0;
    out[at++] = PK_MODEL;
    out[at++] = tok_mode;
    out[at++] = dtm;
    out[at++] = spm;
    out[at++] = pom;
    wr64(out + at, tok[0].t); at += 8;
    at += put_vu(out + at, m);
    size_t hdr = at;
    if (tok_mode != TOK_NONE) at += put_blob(out + at, tok_buf, tok_len);
    at += put_blob(out + at, dt_b, dtl);
    at += put_blob(out + at, sp_b, spl);
    at += put_blob(out + at, po_b, pol);

    *o_dtm = dtm; *o_spm = spm; *o_pom = pom;
    *o_tokl = tok_len; *o_dtl = dtl; *o_spl = spl; *o_pol = pol; *o_hdr = hdr;
    free(tok); free(aux1); free(aux2); free(tok_buf); free(dt_b); free(sp_b); free(po_b);
    return at;
}

static size_t encode_packet(uint8_t *out, const Event *in_raw, unsigned n, uint32_t W, uint32_t H, oes6_stats *st, int level) {
    unsigned ok = (n > 0);
    unsigned nz_pad = 0, n_pex = 0, n_neg = 0, all_pm1 = 1, has_m1 = 0;
    for (unsigned i = 0; i < n && ok; ++i) {
        if (in_raw[i].x >= W || in_raw[i].y >= H) ok = 0;
        if (in_raw[i].pad != 0u) ++nz_pad;
        if (in_raw[i].p != 0 && in_raw[i].p != 1) ++n_pex;
        if (in_raw[i].p != -1 && in_raw[i].p != 1) all_pm1 = 0;
        if (in_raw[i].p == -1) has_m1 = 1;
        if (i > 0 && in_raw[i].t < in_raw[i - 1].t) ++n_neg;
    }
    if (!ok || n < 32u) {
        out[0] = PK_LITERAL;
        memcpy(out + 1, in_raw, (size_t)n * sizeof(Event));
        if (st) { ++st->blocks; st->hdr_bytes += 1u + (size_t)n * sizeof(Event); }
        return 1u + (size_t)n * sizeof(Event);
    }
    unsigned use_psign = (all_pm1 && has_m1);
    if (use_psign) n_pex = 0;
    uint8_t ex_flags = (uint8_t)((nz_pad ? 1u : 0u) | (n_pex ? 2u : 0u) | (n_neg ? 4u : 0u) | (use_psign ? 8u : 0u));
    Event *clean = NULL;
    const Event *in = in_raw;
    uint8_t *ex_blob = NULL;
    size_t ex_len = 0;
    if (ex_flags) {
        clean = malloc((size_t)n * sizeof(Event));
        ex_blob = malloc((size_t)(nz_pad * 8u + n_pex * 8u + n_neg * 16u + 64u));
        if (!clean || !ex_blob) abort();
        uint64_t cur_t = in_raw[0].t;
        for (unsigned i = 0; i < n; ++i) {
            clean[i].x = in_raw[i].x;
            clean[i].y = in_raw[i].y;
            clean[i].p = (int16_t)(use_psign ? (in_raw[i].p == 1) : (in_raw[i].p != 0));
            clean[i].pad = 0;
            if (i == 0) clean[i].t = cur_t;
            else if (in_raw[i].t >= in_raw[i - 1].t) { cur_t += in_raw[i].t - in_raw[i - 1].t; clean[i].t = cur_t; }
            else clean[i].t = cur_t;
        }
        if (ex_flags & 1u) {
            ex_len += put_vu(ex_blob + ex_len, nz_pad);
            unsigned prev = 0;
            for (unsigned i = 0; i < n; ++i) if (in_raw[i].pad != 0u) {
                ex_len += put_vu(ex_blob + ex_len, i - prev);
                wr16(ex_blob + ex_len, in_raw[i].pad); ex_len += 2u;
                prev = i;
            }
        }
        if (ex_flags & 2u) {
            ex_len += put_vu(ex_blob + ex_len, n_pex);
            unsigned prev = 0;
            for (unsigned i = 0; i < n; ++i) if (in_raw[i].p != 0 && in_raw[i].p != 1) {
                ex_len += put_vu(ex_blob + ex_len, i - prev);
                wr16(ex_blob + ex_len, (uint16_t)in_raw[i].p); ex_len += 2u;
                prev = i;
            }
        }
        if (ex_flags & 4u) {
            ex_len += put_vu(ex_blob + ex_len, n_neg);
            unsigned prev = 0;
            for (unsigned i = 1; i < n; ++i) if (in_raw[i].t < in_raw[i - 1].t) {
                ex_len += put_vu(ex_blob + ex_len, i - prev);
                wr64(ex_blob + ex_len, in_raw[i].t); ex_len += 8u;
                prev = i;
            }
        }
        in = clean;
    }

    unsigned dup_cnt = 0, vec_abs = 0;
    for (unsigned i = 1; i < n; ++i)
        if (in[i].t == in[i - 1].t && in[i].y == in[i - 1].y && in[i].x == in[i - 1].x && in[i].p == in[i - 1].p) ++dup_cnt;
    {
        unsigned i = 0;
        while (i < n) {
            uint64_t t0 = in[i].t; uint16_t y0 = in[i].y, x0 = in[i].x, px = x0; int16_t p0 = in[i].p;
            unsigned j = i + 1u;
            while (j < n && in[j].t == t0 && in[j].y == y0 && in[j].p == p0 && in[j].x > px && in[j].x <= x0 + 12u) { px = in[j].x; ++j; }
            vec_abs += (j - i - 1u);
            i = j;
        }
    }

    uint8_t dtm = 0, spm = 0, pom = 0, best_tm = TOK_NONE;
    size_t tokl = 0, dtl = 0, spl = 0, pol = 0, hdr = 0;
    size_t best_len = encode_packet_with_tok(out, in, n, W, H, TOK_NONE, level, &dtm, &spm, &pom, &tokl, &dtl, &spl, &pol, &hdr);

    uint8_t cand_tm = TOK_NONE;
    if (!(ex_flags & 4u)) {
        if (vec_abs * 100u >= n * 5u && vec_abs >= dup_cnt) cand_tm = TOK_VEC12;
        else if (dup_cnt * 100u >= n * 3u) cand_tm = TOK_DUP;
    }

    if (cand_tm != TOK_NONE) {
        uint8_t *alt = malloc(OES6_MAX_PACKET);
        uint8_t d2 = 0, s2 = 0, p2 = 0;
        size_t tl2 = 0, dl2 = 0, sl2 = 0, pl2 = 0, h2 = 0;
        size_t al = encode_packet_with_tok(alt, in, n, W, H, cand_tm, level, &d2, &s2, &p2, &tl2, &dl2, &sl2, &pl2, &h2);
        size_t tmargin = (level == 0 && cand_tm == TOK_VEC12) ? (size_t)(n / 16u) : ((level == 0 && cand_tm == TOK_DUP) ? (size_t)(n / 32u) : 0u);
        if (al + tmargin < best_len) {
            memcpy(out, alt, al); best_len = al; best_tm = cand_tm;
            dtm = d2; spm = s2; pom = p2; tokl = tl2; dtl = dl2; spl = sl2; pol = pl2; hdr = h2;
        }
        free(alt);
    }

    if (ex_flags) {
        out[0] = PK_MODEL_EX;
        out[best_len++] = ex_flags;
        best_len += put_blob(out + best_len, ex_blob, ex_len);
        hdr += 1u + ex_len;
    }
    free(clean); free(ex_blob);

    size_t lit_sz = 1u + (size_t)n * sizeof(Event);
    if (best_len >= lit_sz) {
        out[0] = PK_LITERAL;
        memcpy(out + 1, in_raw, (size_t)n * sizeof(Event));
        best_len = lit_sz;
        if (st) { ++st->blocks; st->hdr_bytes += best_len; }
    } else if (st) {
        ++st->blocks;
        ++st->tok_mode[best_tm];
        ++st->dt_mode[dtm];
        ++st->sp_mode[spm];
        ++st->pol_mode[pom];
        st->tok_bytes += tokl;
        st->dt_bytes += dtl;
        st->sp_bytes += spl;
        st->pol_bytes += pol;
        st->hdr_bytes += hdr;
    }
    return best_len;
}


static int apply_ex_trailer(uint8_t ex_flags, const uint8_t *ex_b, size_t ex_l, Event *out, unsigned n) {
    const uint8_t *ep = ex_b, *eend = ex_b + ex_l;
    if (ex_flags & 8u) {
        for (unsigned i = 0; i < n; ++i) out[i].p = (int16_t)(out[i].p ? 1 : -1);
    }
    if (ex_flags & 1u) {
        uint32_t cnt = 0;
        if (!get_vu(&ep, eend, &cnt) || cnt > n) return 0;
        unsigned idx = 0;
        for (uint32_t k = 0; k < cnt; ++k) {
            uint32_t d = 0;
            if (!get_vu(&ep, eend, &d) || (size_t)(eend - ep) < 2u) return 0;
            idx += d;
            if (idx >= n) return 0;
            out[idx].pad = rd16(ep); ep += 2u;
        }
    }
    if (ex_flags & 2u) {
        uint32_t cnt = 0;
        if (!get_vu(&ep, eend, &cnt) || cnt > n) return 0;
        unsigned idx = 0;
        for (uint32_t k = 0; k < cnt; ++k) {
            uint32_t d = 0;
            if (!get_vu(&ep, eend, &d) || (size_t)(eend - ep) < 2u) return 0;
            idx += d;
            if (idx >= n) return 0;
            out[idx].p = (int16_t)rd16(ep); ep += 2u;
        }
    }
    if (ex_flags & 4u) {
        uint32_t cnt = 0;
        if (!get_vu(&ep, eend, &cnt) || cnt > n) return 0;
        unsigned *idxs = malloc((size_t)(cnt ? cnt : 1u) * 4u);
        uint64_t *targs = malloc((size_t)(cnt ? cnt : 1u) * 8u);
        if (!idxs || !targs) abort();
        unsigned idx = 0;
        int ok = 1;
        for (uint32_t k = 0; k < cnt; ++k) {
            uint32_t d = 0;
            if (!get_vu(&ep, eend, &d) || (size_t)(eend - ep) < 8u) { ok = 0; break; }
            idx += d;
            if (idx >= n) { ok = 0; break; }
            idxs[k] = idx;
            targs[k] = rd64(ep); ep += 8u;
        }
        if (ok) {
            for (uint32_t k = 0; k < cnt; ++k) {
                unsigned s0 = idxs[k], s1 = (k + 1u < cnt) ? idxs[k + 1u] : n;
                uint64_t shift = targs[k] - out[s0].t;
                for (unsigned j = s0; j < s1; ++j) out[j].t += shift;
            }
        }
        free(idxs); free(targs);
        if (!ok) return 0;
    }
    return ep == eend;
}

int oes6_decode_block(const uint8_t *packet, size_t length, uint32_t W, uint32_t H, Event *out, unsigned n) {
    if (length < 1u) return 0;
    if (packet[0] == PK_LITERAL) {
        if (length != 1u + (size_t)n * sizeof(Event)) return 0;
        memcpy(out, packet + 1, (size_t)n * sizeof(Event));
        return 1;
    }
    if ((packet[0] != PK_MODEL && packet[0] != PK_MODEL_EX) || length < 14u) return 0;
    uint8_t is_ex = (packet[0] == PK_MODEL_EX);
    uint8_t tok_mode = packet[1], dt_mode = packet[2], sp_mode = packet[3], pol_mode = packet[4];
    uint64_t t0 = rd64(packet + 5);
    const uint8_t *p = packet + 13, *end = packet + length;
    uint32_t m;
    if (!get_vu(&p, end, &m) || m == 0 || m > n) return 0;

    const uint8_t *tok_b = NULL, *dt_b = NULL, *sp_b = NULL, *po_b = NULL, *ex_b = NULL;
    size_t tok_l = 0, dt_l = 0, sp_l = 0, po_l = 0, ex_l = 0;
    uint8_t ex_flags = 0;
    if (tok_mode != TOK_NONE) { if (!get_blob(&p, end, &tok_b, &tok_l)) return 0; }
    if (!get_blob(&p, end, &dt_b, &dt_l) || !get_blob(&p, end, &sp_b, &sp_l) ||
        !get_blob(&p, end, &po_b, &po_l)) return 0;
    if (is_ex) {
        if (p >= end) return 0;
        ex_flags = *p++;
        if (!get_blob(&p, end, &ex_b, &ex_l) || p != end) return 0;
    } else if (p != end) return 0;

    DecWS *ws = get_ws(W, H);
    int fused_dt_sp = 0;
    if (dt_mode == DT_PLAIN && (sp_mode == SP_XY || sp_mode == SP_DXY || sp_mode == SP_TILE_SUB || sp_mode == SP_ROW_LASTX || sp_mode == SP_RO_TILE)) {
        const uint8_t *dp = dt_b, *de = dt_b + dt_l;
        uint32_t nbig = 0;
        const uint8_t *dt_pl = NULL; size_t dt_pll = 0;
        const uint8_t *bigs = NULL; size_t big_l = 0;
        if (get_vu(&dp, de, &nbig) && nbig <= m && (!nbig || get_blob(&dp, de, &bigs, &big_l))) {
            if (get_blob(&dp, de, &dt_pl, &dt_pll) && dp == de) {
                if (sp_mode == SP_TILE_SUB && sp_l > 1u) {
                    const uint8_t *sp = sp_b, *se = sp_b + sp_l;
                    unsigned cfg = *sp++;
                    unsigned use_mtf = cfg >> 7, sh = (cfg >> 4) & 7u, nsb = cfg & 15u;
                    const uint8_t *pl_loc = NULL; size_t l_loc = 0;
                    if (sh >= 1u && sh <= 3u && nsb >= 1u && nsb <= 16u && get_blob(&sp, se, &pl_loc, &l_loc)) {
                        unsigned step = 1u << sh;
                        unsigned tw = (W + step - 1u) >> sh, th = (H + step - 1u) >> sh;
                        unsigned pw = pow2_bits(tw);
                        size_t nt = (size_t)th << pw;
                        if (nt <= 65535u) {
                            int r0 = plane_begin(dt_pl, dt_pll, ws->dt_s, m, &ws->P[0], ws->tmp_b8);
                            int r2 = plane_begin(pl_loc, l_loc, ws->s2, m, &ws->P[2], ws->tmp_b8);
                            if (!r0 || !r2) return 0;
                            if (r0 == 2) ans_init_state(&ws->P[0]);
                            if (r2 == 2) ans_init_state(&ws->P[2]);
                            unsigned sb_len = (m + nsb - 1u) / nsb;
                            for (unsigned b = 0; b < nsb; ++b) {
                                unsigned i0 = b * sb_len, i1 = i0 + sb_len < m ? i0 + sb_len : m, cnt = i1 - i0;
                                const uint8_t *pl_t; size_t l_t;
                                if (!get_blob(&sp, se, &pl_t, &l_t)) return 0;
                                int r1 = plane_begin(pl_t, l_t, ws->s1 + i0, cnt, &ws->P[1], ws->tmp_b8);
                                if (!r1) return 0;
                                PlaneDec *Q[3]; unsigned nq = 0;
                                if (r0 == 2) Q[nq++] = &ws->P[0];
                                if (r1 == 2) { ans_init_state(&ws->P[1]); Q[nq++] = &ws->P[1]; }
                                if (r2 == 2) Q[nq++] = &ws->P[2];
                                if (nq && !ans_step_multi(Q, nq, cnt)) return 0;
                                if (r1 == 2 && !ans_finish_one(&ws->P[1], cnt)) return 0;
                            }
                            if (sp != se) return 0;
                            if (r0 == 2 && !ans_finish_one(&ws->P[0], m)) return 0;
                            if (r2 == 2 && !ans_finish_one(&ws->P[2], m)) return 0;
                            if (!finish_dt_plain(bigs, big_l, nbig, t0, m, ws->t_a, ws)) return 0;
                            if (use_mtf && !apply_mtf8_decode(ws->s1, ws->s2, m, 1u << (2u * sh), nt, ws->mru)) return 0;
                            if (!unpack_tile_pow2(ws->s1, ws->s2, m, sh, pw, W, H, ws->x_a, ws->y_a)) return 0;
                            fused_dt_sp = 1;
                        }
                    }
                } else if (sp_mode == SP_RO_TILE && sp_l > 2u && ((sp_b[0] >> 3) & 1u) == 0u && ((sp_b[0] >> 7) & 1u) == 0u && (((sp_b[0] & 3u) != 0u) || (((sp_b[0] >> 4) & 3u) == 0u))) {
                    const uint8_t *sp = sp_b, *se = sp_b + sp_l;
                    unsigned cfg = *sp++;
                    unsigned sh = cfg & 3u, use_dy = (cfg >> 2) & 1u;
                    unsigned ni = (cfg >> 4) & 3u, use_mtf = (cfg >> 6) & 1u;
                    const unsigned NSB_RO[4] = { 1u, 4u, 8u, 16u };
                    uint32_t n_sy = 0;
                    const uint8_t *ps = NULL, *pdx = NULL; size_t ls = 0, ldx = 0;
                    if (ni < 4u && get_vu(&sp, se, &n_sy) && n_sy <= m && get_blob(&sp, se, &ps, &ls) &&
                        decode_bit_plane_u64(ps, ls, ws->b64_0, m, &ws->P[0], ws->tmp_b8, ws->s1) &&
                        (!n_sy || get_blob(&sp, se, &pdx, &ldx))) {
                        unsigned n_ns = m - n_sy;
                        unsigned nsb = sh ? NSB_RO[ni] : 1u;
                        int r0 = plane_begin(dt_pl, dt_pll, ws->dt_s, m, &ws->P[0], ws->tmp_b8);
                        int rdx = n_sy ? plane_begin(pdx, ldx, ws->s1, n_sy, &ws->P[3], ws->tmp_b8) : 1;
                        if (!r0 || !rdx) return 0;
                        if (r0 == 2) ans_init_state(&ws->P[0]);
                        if (rdx == 2) ans_init_state(&ws->P[3]);
                        if (sh == 0u) {
                            const uint8_t *px, *py; size_t lx, ly;
                            if (!get_blob(&sp, se, &px, &lx) || !get_blob(&sp, se, &py, &ly) || sp != se) return 0;
                            int r1 = plane_begin(px, lx, ws->s2, n_ns, &ws->P[1], ws->tmp_b8);
                            int r2 = plane_begin(py, ly, ws->s3, n_ns, &ws->P[2], ws->tmp_b8);
                            if (!r1 || !r2) return 0;
                            if (r1 == 2) ans_init_state(&ws->P[1]);
                            if (r2 == 2) ans_init_state(&ws->P[2]);
                            PlaneDec *Q[3]; unsigned nq = 0;
                            if (r0 == 2) Q[nq++] = &ws->P[0];
                            if (r1 == 2) Q[nq++] = &ws->P[1];
                            if (r2 == 2) Q[nq++] = &ws->P[2];
                            if (nq && !ans_step_multi(Q, nq, n_ns)) return 0;
                            if (r1 == 2 && !ans_finish_one(&ws->P[1], n_ns)) return 0;
                            if (r2 == 2 && !ans_finish_one(&ws->P[2], n_ns)) return 0;
                            nq = 0;
                            if (r0 == 2) Q[nq++] = &ws->P[0];
                            if (rdx == 2) Q[nq++] = &ws->P[3];
                            if (nq && !ans_step_multi(Q, nq, n_sy)) return 0;
                            if (rdx == 2 && !ans_finish_one(&ws->P[3], n_sy)) return 0;
                            if (r0 == 2 && !ans_finish_one(&ws->P[0], m)) return 0;
                            if (use_dy) {
                                unzz16_array(ws->s3, n_ns);
                                uint16_t y = 0;
                                for (unsigned i = 0; i < n_ns; ++i) {
                                    y = (uint16_t)((int)y + (int)(int16_t)ws->s3[i]);
                                    if (y >= H) return 0;
                                    ws->s3[i] = y;
                                }
                            } else {
                                for (unsigned i = 0; i < n_ns; ++i) if (ws->s3[i] >= H) return 0;
                            }
                            for (unsigned i = 0; i < n_ns; ++i) if (ws->s2[i] >= W) return 0;
                        } else {
                            unsigned step = 1u << sh;
                            unsigned tw = (W + step - 1u) >> sh, th = (H + step - 1u) >> sh;
                            unsigned pw = pow2_bits(tw);
                            size_t nt = (size_t)th << pw;
                            if (nt > 65535u) return 0;
                            const uint8_t *pl_loc; size_t l_loc;
                            if (!get_blob(&sp, se, &pl_loc, &l_loc)) return 0;
                            int r2 = plane_begin(pl_loc, l_loc, ws->s3, n_ns, &ws->P[2], ws->tmp_b8);
                            if (!r2) return 0;
                            if (r2 == 2) ans_init_state(&ws->P[2]);
                            unsigned sb_len = (n_ns + nsb - 1u) / nsb;
                            for (unsigned b = 0; b < nsb; ++b) {
                                unsigned i0 = b * sb_len, i1 = i0 + sb_len < n_ns ? i0 + sb_len : n_ns, cnt = i1 - i0;
                                const uint8_t *pl_t; size_t l_t;
                                if (!get_blob(&sp, se, &pl_t, &l_t)) return 0;
                                int r1 = plane_begin(pl_t, l_t, ws->s2 + i0, cnt, &ws->P[1], ws->tmp_b8);
                                if (!r1) return 0;
                                PlaneDec *Q[3]; unsigned nq = 0;
                                if (r0 == 2) Q[nq++] = &ws->P[0];
                                if (r1 == 2) { ans_init_state(&ws->P[1]); Q[nq++] = &ws->P[1]; }
                                if (r2 == 2) Q[nq++] = &ws->P[2];
                                if (nq && !ans_step_multi(Q, nq, cnt)) return 0;
                                if (r1 == 2 && !ans_finish_one(&ws->P[1], cnt)) return 0;
                            }
                            if (sp != se) return 0;
                            if (r2 == 2 && !ans_finish_one(&ws->P[2], n_ns)) return 0;
                            PlaneDec *Q[2]; unsigned nq = 0;
                            if (r0 == 2) Q[nq++] = &ws->P[0];
                            if (rdx == 2) Q[nq++] = &ws->P[3];
                            if (nq && !ans_step_multi(Q, nq, n_sy)) return 0;
                            if (rdx == 2 && !ans_finish_one(&ws->P[3], n_sy)) return 0;
                            if (r0 == 2 && !ans_finish_one(&ws->P[0], m)) return 0;
                            if (use_mtf && !apply_mtf8_decode(ws->s2, ws->s3, n_ns, 1u << (2u * sh), nt, ws->mru)) return 0;
                            if (!unpack_tile_pow2(ws->s2, ws->s3, n_ns, sh, pw, W, H, ws->s2, ws->s3)) return 0;
                        }
                        if (!finish_dt_plain(bigs, big_l, nbig, t0, m, ws->t_a, ws)) return 0;
                        unzz16_array(ws->s1, n_sy);
                        const uint16_t *x_ns = ws->s2, *y_ns = ws->s3, *dx_sy = ws->s1;
                        uint16_t px = 0, py = 0;
                        unsigned isy = 0, ins = 0, i = 0;
#if OES6_AVX512
                        const __m256i sh1 = _mm256_setr_epi16(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
                        const __m256i sh2 = _mm256_setr_epi16(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
                        const __m256i sh4 = _mm256_setr_epi16(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
                        const __m256i sh8 = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
                        for (; i + 16u <= m; i += 16u) {
                            uint16_t fm = (uint16_t)((ws->b64_0[i >> 6] >> (i & 63u)) & 0xffffu);
                            unsigned csy = (unsigned)__builtin_popcount(fm);
                            unsigned cns = 16u - csy;
                            if (isy + csy > n_sy || ins + cns > n_ns) return 0;
                            if (fm == 0u) {
                                _mm256_storeu_si256((__m256i *)(ws->x_a + i), _mm256_loadu_si256((const __m256i *)(x_ns + ins)));
                                _mm256_storeu_si256((__m256i *)(ws->y_a + i), _mm256_loadu_si256((const __m256i *)(y_ns + ins)));
                                ins += 16u;
                                px = ws->x_a[i + 15u]; py = ws->y_a[i + 15u];
                                continue;
                            }
                            __mmask16 km = (__mmask16)fm, kn = (__mmask16)(~fm);
                            __m256i xv = _mm256_or_si256(_mm256_maskz_expandloadu_epi16(kn, x_ns + ins),
                                                         _mm256_maskz_expandloadu_epi16(km, dx_sy + isy));
                            __m256i yv = _mm256_maskz_expandloadu_epi16(kn, y_ns + ins);
                            isy += csy; ins += cns;
                            if (fm & 1u) {
                                xv = _mm256_mask_add_epi16(xv, 1, xv, _mm256_set1_epi16((short)px));
                                yv = _mm256_mask_mov_epi16(yv, 1, _mm256_set1_epi16((short)py));
                            }
                            uint16_t m1 = fm & (uint16_t)~1u;
                            if (m1) {
                                xv = _mm256_mask_add_epi16(xv, (__mmask16)m1, xv, _mm256_permutexvar_epi16(sh1, xv));
                                yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m1, sh1, yv);
                                uint16_t m2 = m1 & (uint16_t)(m1 << 1);
                                if (m2) {
                                    xv = _mm256_mask_add_epi16(xv, (__mmask16)m2, xv, _mm256_permutexvar_epi16(sh2, xv));
                                    yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m2, sh2, yv);
                                    uint16_t m4 = m2 & (uint16_t)(m2 << 2);
                                    if (m4) {
                                        xv = _mm256_mask_add_epi16(xv, (__mmask16)m4, xv, _mm256_permutexvar_epi16(sh4, xv));
                                        yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m4, sh4, yv);
                                        uint16_t m8 = m4 & (uint16_t)(m4 << 4);
                                        if (m8) {
                                            xv = _mm256_mask_add_epi16(xv, (__mmask16)m8, xv, _mm256_permutexvar_epi16(sh8, xv));
                                            yv = _mm256_mask_permutexvar_epi16(yv, (__mmask16)m8, sh8, yv);
                                        }
                                    }
                                }
                            }
                            _mm256_storeu_si256((__m256i *)(ws->x_a + i), xv);
                            _mm256_storeu_si256((__m256i *)(ws->y_a + i), yv);
                            px = ws->x_a[i + 15u]; py = ws->y_a[i + 15u];
                        }
#endif
                        for (; i < m; ++i) {
                            unsigned f = (unsigned)((ws->b64_0[i >> 6] >> (i & 63u)) & 1ULL);
                            if (f) {
                                if (isy >= n_sy) return 0;
                                px = (uint16_t)((int)px + (int)(int16_t)dx_sy[isy++]);
                            } else {
                                if (ins >= n_ns) return 0;
                                px = x_ns[ins]; py = y_ns[ins]; ++ins;
                            }
                            ws->x_a[i] = px; ws->y_a[i] = py;
                        }
                        if (isy != n_sy || ins != n_ns) return 0;
                        fused_dt_sp = 1;
                    }
                } else {
                    const uint8_t *sp = sp_b, *se = sp_b + sp_l;
                    const uint8_t *sp1 = NULL, *sp2 = NULL; size_t l1 = 0, l2 = 0;
                    unsigned cfg = 0;
                    int can_sp = 0;
                    if (sp_mode == SP_XY || sp_mode == SP_DXY) {
                        if (get_blob(&sp, se, &sp1, &l1) && get_blob(&sp, se, &sp2, &l2) && sp == se) can_sp = 1;
                    } else if (sp_mode == SP_ROW_LASTX && sp < se && H <= 2048u) {
                        cfg = *sp++;
                        if ((cfg & 2u) == 0u && get_blob(&sp, se, &sp1, &l1) && get_blob(&sp, se, &sp2, &l2) && sp == se) can_sp = 1;
                    }
                    if (can_sp) {
                        PlaneDec *Q[3]; unsigned nq = 0;
                        uint16_t *o1 = (sp_mode == SP_XY) ? ws->x_a : ws->s1;
                        uint16_t *o2 = (sp_mode == SP_XY) ? ws->y_a : ws->s2;
                        int r0 = plane_begin(dt_pl, dt_pll, ws->dt_s, m, &ws->P[0], ws->tmp_b8);
                        int r1 = plane_begin(sp1, l1, o1, m, &ws->P[1], ws->tmp_b8);
                        int r2 = plane_begin(sp2, l2, o2, m, &ws->P[2], ws->tmp_b8);
                        if (!r0 || !r1 || !r2) return 0;
                        if (r0 == 2) Q[nq++] = &ws->P[0];
                        if (r1 == 2) Q[nq++] = &ws->P[1];
                        if (r2 == 2) Q[nq++] = &ws->P[2];
                        if (!ans_run_multi(Q, nq, m)) return 0;
                        if (!finish_dt_plain(bigs, big_l, nbig, t0, m, ws->t_a, ws)) return 0;
                        if (sp_mode == SP_DXY) {
                            uint16_t x = 0, y = 0;
                            for (unsigned i = 0; i < m; ++i) {
                                x = (uint16_t)((int)x + unzz16(ws->s1[i]));
                                y = (uint16_t)((int)y + unzz16(ws->s2[i]));
                                ws->x_a[i] = x; ws->y_a[i] = y;
                            }
                        } else if (sp_mode == SP_ROW_LASTX) {
                            uint16_t last_x[2048] = {0};
                            uint16_t prev_y = 0;
                            if (cfg & 1u) {
                                uint64_t pt = ws->t_a[0];
                                for (unsigned i = 0; i < m; ++i) {
                                    uint64_t t = ws->t_a[i];
                                    unsigned base_y = (i > 0 && t == pt) ? prev_y : 0u;
                                    uint16_t y = (uint16_t)((int)base_y + (int)unzz16(ws->s1[i]));
                                    if (y >= H) return 0;
                                    uint16_t x = (uint16_t)((int)last_x[y] + (int)unzz16(ws->s2[i]));
                                    last_x[y] = x; prev_y = y; pt = t;
                                    ws->x_a[i] = x; ws->y_a[i] = y;
                                }
                            } else {
                                for (unsigned i = 0; i < m; ++i) {
                                    uint16_t y = (uint16_t)((int)prev_y + (int)unzz16(ws->s1[i]));
                                    if (y >= H) return 0;
                                    uint16_t x = (uint16_t)((int)last_x[y] + (int)unzz16(ws->s2[i]));
                                    last_x[y] = x; prev_y = y;
                                    ws->x_a[i] = x; ws->y_a[i] = y;
                                }
                            }
                        }
                        fused_dt_sp = 1;
                    }
                }
            }
        }
    }
    if (!fused_dt_sp) {
        if (!decode_dt_section(dt_b, dt_l, dt_mode, t0, m, ws->t_a, ws)) return 0;
        if (!decode_spatial_section(sp_b, sp_l, sp_mode, W, H, m, ws)) return 0;
    }

    if (tok_mode == TOK_NONE) {
        if (m != n) return 0;
        if (!decode_pol_section(po_b, po_l, pol_mode, W, H, m, ws, out)) return 0;
        if (is_ex && !apply_ex_trailer(ex_flags, ex_b, ex_l, out, n)) return 0;
        return 1;
    }
    if (!decode_pol_section(po_b, po_l, pol_mode, W, H, m, ws, NULL)) return 0;

    if (tok_mode == TOK_DUP) {
        const uint8_t *tp = tok_b, *tend = tok_b + tok_l;
        const uint8_t *p1; size_t l1;
        if (!get_blob(&tp, tend, &p1, &l1) || !decode_bit_plane_u8(p1, l1, ws->u8_b, m, &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
        uint32_t n_dup = 0;
        if (!get_vu(&tp, tend, &n_dup) || n_dup > m) return 0;
        if (n_dup) {
            const uint8_t *p2; size_t l2;
            if (!get_blob(&tp, tend, &p2, &l2) || tp != tend) return 0;
            if (!decode_plane(p2, l2, ws->s2, n_dup, &ws->P[0], ws->tmp_b8)) return 0;
        } else if (tp != tend) return 0;
        ws->s2[n_dup] = 0;
        unsigned pos = 0, id = 0;
        for (unsigned i = 0; i < m; ++i) {
            unsigned hd = ws->u8_b[i];
            if (pos + 1u + hd > n) return 0;
            Event e = {ws->x_a[i], ws->y_a[i], (int16_t)ws->p_a[i], 0, ws->t_a[i]};
            out[pos] = e;
            if (pos + 1u < n) out[pos + 1u] = e;
            unsigned ex = hd ? ws->s2[id] : 0u;
            id += hd;
            if (__builtin_expect(ex != 0u, 0)) {
                if (pos + 2u + ex > n) return 0;
                for (unsigned k = 0; k < ex; ++k) out[pos + 2u + k] = e;
            }
            pos += 1u + hd + ex;
        }
        if (pos != n || id != n_dup) return 0;
        if (is_ex && !apply_ex_trailer(ex_flags, ex_b, ex_l, out, n)) return 0;
        return 1;
    }
    if (tok_mode == TOK_VEC12) {
        const uint8_t *tp = tok_b, *tend = tok_b + tok_l;
        const uint8_t *p1; size_t l1;
        if (!get_blob(&tp, tend, &p1, &l1) || !decode_bit_plane_u8(p1, l1, ws->u8_a, m, &ws->P[0], ws->tmp_b8, ws->s1)) return 0;
        uint32_t n_vec;
        if (!get_vu(&tp, tend, &n_vec) || n_vec > m) return 0;
        if (n_vec) {
            const uint8_t *p2; size_t l2;
            if (!get_blob(&tp, tend, &p2, &l2) || tp != tend) return 0;
            if (!decode_plane(p2, l2, ws->s2, n_vec, &ws->P[0], ws->tmp_b8)) return 0;
        } else if (tp != tend) return 0;
        unsigned pos = 0, iv = 0;
        for (unsigned i = 0; i < m; ++i) {
            if (pos >= n) return 0;
            uint16_t x0 = ws->x_a[i], y0 = ws->y_a[i];
            int16_t p0 = (int16_t)ws->p_a[i];
            uint64_t t = ws->t_a[i];
            out[pos++] = (Event){x0, y0, p0, 0, t};
            if (__builtin_expect(ws->u8_a[i] != 0u, 0)) {
                if (iv >= n_vec) return 0;
                uint32_t mask = ws->s2[iv++];
                while (mask) {
                    unsigned b = (unsigned)__builtin_ctz(mask);
                    mask &= mask - 1u;
                    if (pos >= n) return 0;
                    out[pos++] = (Event){(uint16_t)(x0 + 1u + b), y0, p0, 0, t};
                }
            }
        }
        if (pos != n || iv != n_vec) return 0;
        if (is_ex && !apply_ex_trailer(ex_flags, ex_b, ex_l, out, n)) return 0;
        return 1;
    }
    return 0;
}

size_t oes6_encode_block(const Event *in, unsigned n, uint32_t width, uint32_t height, uint8_t *out, oes6_stats *st, int level) {
    return encode_packet(out, in, n, width, height, st, level);
}

size_t oes6_bound(size_t n) {
    size_t b64 = (n + 65535u) / 65536u;
    if (!b64) b64 = 1u;
    return FHEAD + DIRE * b64 + n * 20u + b64 * 65536u + (size_t)OES6_MAX_PACKET;
}

static inline uint32_t wire_blk_sz(const uint8_t *wire) {
    uint32_t bs = rd32(wire + 36);
    if (bs == 0u) bs = 65536u;
    return bs;
}

size_t oes6_encode(const Event *in, size_t n, uint32_t width, uint32_t height, uint8_t *wire, oes6_stats *st, int level) {
    uint32_t bs = 65536u;
    if (level >= 1) {
        if (n > 16000000u) bs = 262144u;
        else if (n > 2000000u) bs = 131072u;
        else bs = 65536u;
    }
    size_t blocks = (n + bs - 1u) / bs;
    uint32_t mono = 1;
    for (size_t i = 1; i < n; ++i) mono &= (in[i].t >= in[i - 1].t);
    memcpy(wire, "OESTORE6", 8);
    wr64(wire + 8, n);
    wr32(wire + 16, width);
    wr32(wire + 20, height);
    wr32(wire + 32, mono);
    wr32(wire + 36, bs);
    size_t base = FHEAD + DIRE * blocks;
    uint8_t **pkts = calloc(blocks ? blocks : 1, sizeof(uint8_t *));
    size_t *lens = calloc(blocks ? blocks : 1, sizeof(size_t));
    oes6_stats *parts = calloc(blocks ? blocks : 1, sizeof(oes6_stats));
    if (!pkts || !lens || !parts) abort();

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t b = 0; b < blocks; ++b) {
        unsigned m = (unsigned)(n - b * bs < bs ? n - b * bs : bs);
        uint8_t *tmp = malloc(OES6_MAX_PACKET);
        if (!tmp) abort();
        size_t l = encode_packet(tmp, in + b * bs, m, width, height, &parts[b], level);
        pkts[b] = realloc(tmp, l ? l : 1);
        lens[b] = l;
    }

    if (st) memset(st, 0, sizeof(*st));
    size_t at = base;
    for (size_t b = 0; b < blocks; ++b) {
        wr64(wire + FHEAD + DIRE * b, at);
        wr64(wire + FHEAD + DIRE * b + 8, in[b * bs].t);
        memcpy(wire + at, pkts[b], lens[b]);
        free(pkts[b]);
        at += lens[b];
        if (st) {
            st->blocks += parts[b].blocks;
            for (int k = 0; k < 3; ++k) st->tok_mode[k] += parts[b].tok_mode[k];
            for (int k = 0; k < 6; ++k) st->dt_mode[k] += parts[b].dt_mode[k];
            for (int k = 0; k < 14; ++k) st->sp_mode[k] += parts[b].sp_mode[k];
            for (int k = 0; k < 8; ++k) st->pol_mode[k] += parts[b].pol_mode[k];
            st->dt_bytes += parts[b].dt_bytes;
            st->sp_bytes += parts[b].sp_bytes;
            st->pol_bytes += parts[b].pol_bytes;
            st->tok_bytes += parts[b].tok_bytes;
            st->hdr_bytes += parts[b].hdr_bytes + DIRE;
        }
    }
    if (st) st->hdr_bytes += FHEAD;
    wr64(wire + 24, at);
    free(pkts); free(lens); free(parts);
    return at;
}

int oes6_check(const uint8_t *wire, size_t size, uint64_t *n, uint32_t *width, uint32_t *height, uint64_t *blocks) {
    if (size < FHEAD || memcmp(wire, "OESTORE6", 8) || rd64(wire + 24) != size) return 0;
    uint32_t bs = wire_blk_sz(wire);
    if (bs < 1024u || bs > BLK || (bs & (bs - 1u)) != 0u) return 0;
    uint64_t m = rd64(wire + 8), nb = (m + bs - 1u) / bs;
    if (nb > (size - FHEAD) / DIRE) return 0;
    uint64_t prev = FHEAD + DIRE * nb;
    for (uint64_t b = 0; b < nb; ++b) {
        uint64_t off = rd64(wire + FHEAD + DIRE * b);
        if (off >= size || (b ? off <= prev : off != prev)) return 0;
        prev = off;
    }
    if (!nb && size != FHEAD) return 0;
    *n = m; *width = rd32(wire + 16); *height = rd32(wire + 20); *blocks = nb;
    return 1;
}

uint64_t oes6_block_offset(const uint8_t *wire, uint64_t b) { return rd64(wire + FHEAD + DIRE * b); }
uint64_t oes6_block_t0(const uint8_t *wire, uint64_t b) { return rd64(wire + FHEAD + DIRE * b + 8); }

int oes6_decode_range(const uint8_t *wire, size_t size, uint64_t b0, uint64_t b1, Event *out, unsigned workers) {
    uint32_t bs = wire_blk_sz(wire);
    if (bs < 1024u || bs > BLK || (bs & (bs - 1u)) != 0u) return 0;
    uint64_t n = rd64(wire + 8), nb = (n + bs - 1u) / bs;
    uint32_t W = rd32(wire + 16), H = rd32(wire + 20);
    if (b1 > nb || b0 > b1) return 0;
    int ok = 1;
    if (workers <= 1u) {
        for (uint64_t b = b0; b < b1; ++b) {
            size_t at = rd64(wire + FHEAD + DIRE * b);
            size_t end = b + 1 == nb ? size : rd64(wire + FHEAD + DIRE * (b + 1));
            unsigned m = (unsigned)(n - b * bs < bs ? n - b * bs : bs);
            ok &= oes6_decode_block(wire + at, end - at, W, H, out + (b - b0) * bs, m);
        }
        return ok;
    }
    #pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(&:ok)
    for (uint64_t b = b0; b < b1; ++b) {
        size_t at = rd64(wire + FHEAD + DIRE * b);
        size_t end = b + 1 == nb ? size : rd64(wire + FHEAD + DIRE * (b + 1));
        unsigned m = (unsigned)(n - b * bs < bs ? n - b * bs : bs);
        ok &= oes6_decode_block(wire + at, end - at, W, H, out + (b - b0) * bs, m);
    }
    return ok;
}

int oes6_decode(const uint8_t *wire, size_t size, Event *out, unsigned workers) {
    uint32_t bs = wire_blk_sz(wire);
    if (bs < 1024u || bs > BLK || (bs & (bs - 1u)) != 0u) return 0;
    uint64_t n = rd64(wire + 8);
    return oes6_decode_range(wire, size, 0, (n + bs - 1u) / bs, out, workers);
}
