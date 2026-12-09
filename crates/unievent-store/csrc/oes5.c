#define _POSIX_C_SOURCE 200809L
#include "oes5.h"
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
#define OES5_AVX512 1
#endif

enum {
    BLK = OES5_BLOCK,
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
enum { PK_LITERAL = 0, PK_MODEL = 1 };
enum { TOK_NONE = 0, TOK_DUP = 1, TOK_VEC12 = 2 };
enum { DT_PLAIN = 0, DT_SUB = 1, DT_ZRUN = 2, DT_CTX_SIMD = 3 };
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
    SP_CTX_ROW_WF = 9
};
enum { POL_PLAIN = 0, POL_ROW_PDEP = 1, POL_CELL_2CTX = 2, POL_BIN64 = 3 };

typedef oes5_event Event;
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
    size_t bytes = 1u + 8u + book_sz + sizeof(state) + 2u * (nw + ne) + 2u;
    if (bytes < best && nw < 65536u && ne < 65536u && book_sz < 65536u) {
        out[0] = PL_ANS;
        wr16(out + 1, (uint16_t)book_sz);
        wr16(out + 3, (uint16_t)(entries | (use12 << 14) | ((escape != ESC) << 15)));
        wr16(out + 5, (uint16_t)nw);
        wr16(out + 7, (uint16_t)ne);
        memcpy(out + 9, book, book_sz);
        uint8_t *body = out + 9 + book_sz;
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
#if OES5_AVX512 && defined(__BMI2__)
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
#if OES5_AVX512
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
#if OES5_AVX512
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
#if OES5_AVX512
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
    if (in[0] != PL_ANS || len < 9u + 4u * LANES + 2u) return 0;
    unsigned bsz = rd16(in + 1);
    unsigned h3 = rd16(in + 3);
    unsigned ent = h3 & 16383u, use12 = (h3 >> 14) & 1u, wide = h3 >> 15;
    unsigned sc = use12 ? 12u : 11u, sl = 1u << sc;
    unsigned nw = rd16(in + 5), ne = rd16(in + 7);
    if (ent < 2u || ent > KEEP + 2u || ne > n ||
        len != 9u + bsz + 4u * LANES + 2u * ((size_t)nw + ne) + 2u) return 0;
    const uint8_t *bp = in + 9, *bend = in + 9 + bsz;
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
#if OES5_AVX512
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
#if OES5_AVX512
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
#if OES5_AVX512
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
#if OES5_AVX512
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
#if OES5_AVX512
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
    uint8_t u8_a[BLK + 64], u8_b[BLK + 64];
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
#if OES5_AVX512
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
#if OES5_AVX512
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
#if OES5_AVX512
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
#if OES5_AVX512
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
        uint8_t sb_cls[32];
        double sb_mean[32];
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

    if (level >= 1 && m >= 2048u) {
        const unsigned SB = 4096u;
        unsigned nsb = (m + SB - 1u) / SB;
        uint8_t sb_cls[32];
        double sb_mean[32];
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
        if (K < 1u || K > 4u || nsb > 32u || (size_t)(end - p) < nsb) return 0;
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
#if OES5_AVX512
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
    if (mode == DT_CTX_SIMD) {
        if (len < 2u) return 0;
        unsigned K = *p++, nsb = *p++;
        if (K < 1u || K > 4u || nsb > 32u || (size_t)(end - p) < nsb) return 0;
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

    if (level >= 1) {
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

        size_t sp_margin = (level >= 1) ? 0u : (size_t)(m / 128u);
        unsigned split_sy = (hp_len + sp_margin < hs_len) ? 1u : 0u;
        const uint8_t *hdr_ro = split_sy ? h_split : h_single;
        size_t hlen = split_sy ? hp_len : hs_len;

        {
            for (unsigned i = 0; i < n_ns; ++i) s3[i] = zz16(i ? (int)s2[i] - (int)s2[i - 1] : (int)s2[i]);
            uint8_t *pl_y = malloc((size_t)n_ns * 2u + 16384u);
            uint8_t *pl_dy = malloc((size_t)n_ns * 2u + 16384u);
            size_t ly = encode_plane_lv(pl_y, s2, n_ns, 1, level);
            size_t ldy = encode_plane_lv(pl_dy, s3, n_ns, 1, level);
            unsigned use_dy = (ldy < ly) ? 1u : 0u;
            size_t cat = 0;
            cand[cat++] = (uint8_t)((split_sy << 3) | (use_dy << 2));
            memcpy(cand + cat, hdr_ro, hlen); cat += hlen;
            size_t lx = encode_plane_lv(pl, s1, n_ns, 1, level); cat += put_blob(cand + cat, pl, lx);
            if (use_dy) cat += put_blob(cand + cat, pl_dy, ldy);
            else cat += put_blob(cand + cat, pl_y, ly);
            if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_RO_TILE; }
            free(pl_y); free(pl_dy);
        }

        const unsigned NSB_RO[3] = { 1u, 4u, 8u };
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
            int max_ni = (sh == 3u) ? 3 : 2;
            for (int ni = 0; ni < max_ni; ++ni) {
                unsigned nsb = NSB_RO[ni];
                if (nsb > 1u && n_ns < nsb * 1024u) continue;
                uint8_t *tbuf = malloc((size_t)n_ns * 2u + 32768u);
                size_t tlen = 0;
                unsigned sb_len = (n_ns + nsb - 1u) / nsb;
                for (unsigned b = 0; b < nsb; ++b) {
                    unsigned i0 = b * sb_len, i1 = i0 + sb_len < n_ns ? i0 + sb_len : n_ns;
                    size_t lt = encode_plane_lv(pl, tid_ns + i0, i1 - i0, 0, level);
                    tlen += put_blob(tbuf + tlen, pl, lt);
                }
                {
                    size_t cat = 0;
                    cand[cat++] = (uint8_t)((ni << 4) | (split_sy << 3) | sh);
                    memcpy(cand + cat, hdr_ro, hlen); cat += hlen;
                    cat += put_blob(cand + cat, pl_loc, l_loc);
                    memcpy(cand + cat, tbuf, tlen); cat += tlen;
                    if (cat < best_len) { best_len = cat; memcpy(best_b, cand, cat); *chosen_mode = SP_RO_TILE; }
                }
                if (sh >= 2u && l_mtf < l_loc) {
                    size_t cat = 0;
                    cand[cat++] = (uint8_t)(0x40u | (ni << 4) | (split_sy << 3) | sh);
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
        free(h_single); free(h_split); free(pl_dx);
    }

    if (level >= 1) {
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
    if (mode == SP_RO_TILE) {
        if (p >= end) return 0;
        unsigned cfg = *p++;
        unsigned sh = cfg & 3u, use_dy = (cfg >> 2) & 1u, split_sy = (cfg >> 3) & 1u;
        unsigned ni = (cfg >> 4) & 3u, use_mtf = (cfg >> 6) & 1u;
        const unsigned NSB_RO[3] = { 1u, 4u, 8u };
        if (ni >= 3u) return 0;
        unsigned nsb = sh ? NSB_RO[ni] : 1u;
        uint32_t n_sy = 0;
        if (!split_sy) {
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
#if OES5_AVX512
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
#if OES5_AVX512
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

    if (level >= 1) {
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
#if OES5_AVX512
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
#if OES5_AVX512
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

static size_t encode_packet(uint8_t *out, const Event *in, unsigned n, uint32_t W, uint32_t H, oes5_stats *st, int level) {
    unsigned ok = (n > 0);
    for (unsigned i = 0; i < n && ok; ++i) {
        if (in[i].x >= W || in[i].y >= H || (in[i].p != 0 && in[i].p != 1)) ok = 0;
        if (i > 0 && in[i].t < in[i - 1].t) ok = 0;
    }
    if (!ok || n < 32u) {
        out[0] = PK_LITERAL;
        memcpy(out + 1, in, (size_t)n * sizeof(Event));
        if (st) { ++st->blocks; st->hdr_bytes += 1u + (size_t)n * sizeof(Event); }
        return 1u + (size_t)n * sizeof(Event);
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
    if (vec_abs * 100u >= n * 5u && vec_abs >= dup_cnt) cand_tm = TOK_VEC12;
    else if (dup_cnt * 100u >= n * 3u) cand_tm = TOK_DUP;

    if (cand_tm != TOK_NONE) {
        uint8_t *alt = malloc(OES5_MAX_PACKET);
        uint8_t d2 = 0, s2 = 0, p2 = 0;
        size_t tl2 = 0, dl2 = 0, sl2 = 0, pl2 = 0, h2 = 0;
        size_t al = encode_packet_with_tok(alt, in, n, W, H, cand_tm, level, &d2, &s2, &p2, &tl2, &dl2, &sl2, &pl2, &h2);
        size_t tmargin = (level == 0 && cand_tm == TOK_VEC12) ? (size_t)(n / 16u) : 0u;
        if (al + tmargin < best_len) {
            memcpy(out, alt, al); best_len = al; best_tm = cand_tm;
            dtm = d2; spm = s2; pom = p2; tokl = tl2; dtl = dl2; spl = sl2; pol = pl2; hdr = h2;
        }
        free(alt);
    }

    size_t lit_sz = 1u + (size_t)n * sizeof(Event);
    if (best_len >= lit_sz) {
        out[0] = PK_LITERAL;
        memcpy(out + 1, in, (size_t)n * sizeof(Event));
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

int oes5_decode_block(const uint8_t *packet, size_t length, uint32_t W, uint32_t H, Event *out, unsigned n) {
    if (length < 1u) return 0;
    if (packet[0] == PK_LITERAL) {
        if (length != 1u + (size_t)n * sizeof(Event)) return 0;
        memcpy(out, packet + 1, (size_t)n * sizeof(Event));
        return 1;
    }
    if (packet[0] != PK_MODEL || length < 14u) return 0;
    uint8_t tok_mode = packet[1], dt_mode = packet[2], sp_mode = packet[3], pol_mode = packet[4];
    uint64_t t0 = rd64(packet + 5);
    const uint8_t *p = packet + 13, *end = packet + length;
    uint32_t m;
    if (!get_vu(&p, end, &m) || m == 0 || m > n) return 0;

    const uint8_t *tok_b = NULL, *dt_b = NULL, *sp_b = NULL, *po_b = NULL;
    size_t tok_l = 0, dt_l = 0, sp_l = 0, po_l = 0;
    if (tok_mode != TOK_NONE) { if (!get_blob(&p, end, &tok_b, &tok_l)) return 0; }
    if (!get_blob(&p, end, &dt_b, &dt_l) || !get_blob(&p, end, &sp_b, &sp_l) ||
        !get_blob(&p, end, &po_b, &po_l) || p != end) return 0;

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
                } else if (sp_mode == SP_RO_TILE && sp_l > 2u && ((sp_b[0] >> 3) & 1u) == 0u) {
                    const uint8_t *sp = sp_b, *se = sp_b + sp_l;
                    unsigned cfg = *sp++;
                    unsigned sh = cfg & 3u, use_dy = (cfg >> 2) & 1u;
                    unsigned ni = (cfg >> 4) & 3u, use_mtf = (cfg >> 6) & 1u;
                    const unsigned NSB_RO[3] = { 1u, 4u, 8u };
                    uint32_t n_sy = 0;
                    const uint8_t *ps = NULL, *pdx = NULL; size_t ls = 0, ldx = 0;
                    if (ni < 3u && get_vu(&sp, se, &n_sy) && n_sy <= m && get_blob(&sp, se, &ps, &ls) &&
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
#if OES5_AVX512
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
        return decode_pol_section(po_b, po_l, pol_mode, W, H, m, ws, out);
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
        return pos == n && id == n_dup;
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
        return pos == n && iv == n_vec;
    }
    return 0;
}

size_t oes5_encode_block(const Event *in, unsigned n, uint32_t width, uint32_t height, uint8_t *out, oes5_stats *st, int level) {
    return encode_packet(out, in, n, width, height, st, level);
}

size_t oes5_bound(size_t n) {
    size_t blocks = (n + BLK - 1u) / BLK;
    return FHEAD + DIRE * blocks + blocks * (size_t)OES5_MAX_PACKET;
}

size_t oes5_encode(const Event *in, size_t n, uint32_t width, uint32_t height, uint8_t *wire, oes5_stats *st, int level) {
    size_t blocks = (n + BLK - 1u) / BLK;
    uint32_t mono = 1;
    for (size_t i = 1; i < n; ++i) mono &= (in[i].t >= in[i - 1].t);
    memcpy(wire, "OESTORE5", 8);
    wr64(wire + 8, n);
    wr32(wire + 16, width);
    wr32(wire + 20, height);
    wr32(wire + 32, mono);
    wr32(wire + 36, 0);
    size_t base = FHEAD + DIRE * blocks;
    uint8_t **pkts = calloc(blocks ? blocks : 1, sizeof(uint8_t *));
    size_t *lens = calloc(blocks ? blocks : 1, sizeof(size_t));
    oes5_stats *parts = calloc(blocks ? blocks : 1, sizeof(oes5_stats));
    if (!pkts || !lens || !parts) abort();

    #pragma omp parallel for schedule(dynamic, 2)
    for (size_t b = 0; b < blocks; ++b) {
        unsigned m = (unsigned)(n - b * BLK < BLK ? n - b * BLK : BLK);
        uint8_t *tmp = malloc(OES5_MAX_PACKET);
        if (!tmp) abort();
        size_t l = encode_packet(tmp, in + b * BLK, m, width, height, &parts[b], level);
        pkts[b] = realloc(tmp, l ? l : 1);
        lens[b] = l;
    }

    if (st) memset(st, 0, sizeof(*st));
    size_t at = base;
    for (size_t b = 0; b < blocks; ++b) {
        wr64(wire + FHEAD + DIRE * b, at);
        wr64(wire + FHEAD + DIRE * b + 8, in[b * BLK].t);
        memcpy(wire + at, pkts[b], lens[b]);
        free(pkts[b]);
        at += lens[b];
        if (st) {
            st->blocks += parts[b].blocks;
            for (int k = 0; k < 3; ++k) st->tok_mode[k] += parts[b].tok_mode[k];
            for (int k = 0; k < 4; ++k) st->dt_mode[k] += parts[b].dt_mode[k];
            for (int k = 0; k < 12; ++k) st->sp_mode[k] += parts[b].sp_mode[k];
            for (int k = 0; k < 6; ++k) st->pol_mode[k] += parts[b].pol_mode[k];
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

int oes5_check(const uint8_t *wire, size_t size, uint64_t *n, uint32_t *width, uint32_t *height, uint64_t *blocks) {
    if (size < FHEAD || memcmp(wire, "OESTORE5", 8) || rd64(wire + 24) != size) return 0;
    uint64_t m = rd64(wire + 8), nb = (m + BLK - 1u) / BLK;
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

uint64_t oes5_block_offset(const uint8_t *wire, uint64_t b) { return rd64(wire + FHEAD + DIRE * b); }
uint64_t oes5_block_t0(const uint8_t *wire, uint64_t b) { return rd64(wire + FHEAD + DIRE * b + 8); }

int oes5_decode_range(const uint8_t *wire, size_t size, uint64_t b0, uint64_t b1, Event *out, unsigned workers) {
    uint64_t n = rd64(wire + 8), nb = (n + BLK - 1u) / BLK;
    uint32_t W = rd32(wire + 16), H = rd32(wire + 20);
    if (b1 > nb || b0 > b1) return 0;
    int ok = 1;
    if (workers <= 1u) {
        for (uint64_t b = b0; b < b1; ++b) {
            size_t at = rd64(wire + FHEAD + DIRE * b);
            size_t end = b + 1 == nb ? size : rd64(wire + FHEAD + DIRE * (b + 1));
            unsigned m = (unsigned)(n - b * BLK < BLK ? n - b * BLK : BLK);
            ok &= oes5_decode_block(wire + at, end - at, W, H, out + (b - b0) * BLK, m);
        }
        return ok;
    }
    #pragma omp parallel for num_threads(workers) schedule(dynamic, 2) reduction(&:ok)
    for (uint64_t b = b0; b < b1; ++b) {
        size_t at = rd64(wire + FHEAD + DIRE * b);
        size_t end = b + 1 == nb ? size : rd64(wire + FHEAD + DIRE * (b + 1));
        unsigned m = (unsigned)(n - b * BLK < BLK ? n - b * BLK : BLK);
        ok &= oes5_decode_block(wire + at, end - at, W, H, out + (b - b0) * BLK, m);
    }
    return ok;
}

int oes5_decode(const uint8_t *wire, size_t size, Event *out, unsigned workers) {
    uint64_t n = rd64(wire + 8);
    return oes5_decode_range(wire, size, 0, (n + BLK - 1u) / BLK, out, workers);
}
