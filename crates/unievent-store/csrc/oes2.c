#define _POSIX_C_SOURCE 200809L
#include "oes2.h"
#include <limits.h>
#ifndef _WIN32
#include <pthread.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error oes2 requires a little-endian target
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VBMI2__)
#define VECTOR_ANS 1
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#ifndef OES3_SCALE
#define OES3_SCALE 11
#endif
#ifndef OES3_KEEP
#define OES3_KEEP ((1 << OES3_SCALE) / 2 - 1)
#endif
enum { BLOCK = OES2_BLOCK, LANES = 16, SCALE = OES3_SCALE, SLOTS = 1 << SCALE,
       ESC = 4095, KEEP = OES3_KEEP, HEAD = 40, DIRE = 16, PHEAD = 28 };
enum { TIME, X, Y, P, FIELDS };
enum { LITERAL, MODEL };
enum { RAW, CONST, ANS, BITMAP, SPLIT };

typedef oes2_event Event;
_Static_assert(sizeof(Event) == 16, "event layout");

static uint16_t u16(const void *p) { uint16_t n; memcpy(&n, p, 2); return n; }
static uint32_t u32(const void *p) { uint32_t n; memcpy(&n, p, 4); return n; }
static uint64_t u64(const void *p) { uint64_t n; memcpy(&n, p, 8); return n; }
static void put16(void *p, uint16_t n) { memcpy(p, &n, 2); }
static void put32(void *p, uint32_t n) { memcpy(p, &n, 4); }
static void put64(void *p, uint64_t n) { memcpy(p, &n, 8); }

static size_t put_varint(uint8_t *out, unsigned v)
{
    size_t k = 0;
    while (v >= 128) { out[k++] = (uint8_t)(v | 128); v >>= 7; }
    out[k++] = (uint8_t)v;
    return k;
}

static int get_varint(const uint8_t **p, const uint8_t *end, unsigned *v)
{
    unsigned r = 0, s = 0;
    while (*p < end && s < 28) {
        uint8_t b = *(*p)++;
        r |= (unsigned)(b & 127) << s;
        if (!(b & 128)) { *v = r; return 1; }
        s += 7;
    }
    return 0;
}

typedef struct { uint16_t symbol; uint32_t count; } Rank;

static int compare_rank(const void *a, const void *b)
{
    uint32_t x = ((const Rank *)a)->count, y = ((const Rank *)b)->count;
    return (y > x) - (y < x);
}

static size_t encode_symbols(uint8_t *out, const uint16_t *in, unsigned n, uint64_t *book_bytes)
{
    if (n == 0) { out[0] = RAW; return 1; }
    unsigned highest = 0, equal = 1;
    for (unsigned i = 0; i < n; ++i) {
        unsigned s = in[i];
        if (s > highest) highest = s;
        equal &= s == in[0];
    }
    if (equal) { out[0] = CONST; put16(out + 1, in[0]); return 3; }

    unsigned raw_width = highest < 256 ? 1 : 2;
    size_t best = 2 + (size_t)n * raw_width;
    size_t best_book = 0;
    if (highest == 1) {
        size_t bytes = (n + 7) / 8;
        out[0] = BITMAP;
        memset(out + 1, 0, bytes);
        for (unsigned i = 0; i < n; ++i) out[1 + i / 8] |= in[i] << (i & 7);
        best = bytes + 1;
    } else {
        out[0] = RAW;
        out[1] = raw_width;
        if (raw_width == 2) memcpy(out + 2, in, 2 * (size_t)n);
        else for (unsigned i = 0; i < n; ++i) out[2 + i] = (uint8_t)in[i];
    }

    unsigned escape = highest >= ESC ? UINT16_MAX : ESC;
    uint32_t *count = calloc(escape + 1, sizeof(uint32_t));
    uint16_t *freq = calloc(escape + 1, sizeof(uint16_t));
    uint16_t *start = calloc(escape + 1, sizeof(uint16_t));
    Rank *ranked = malloc((highest + 1) * sizeof(Rank));
    if (!count || !freq || !start || !ranked) abort();
    for (unsigned i = 0; i < n; ++i) ++count[in[i]];
    unsigned used = 0;
    for (unsigned s = 0; s <= highest && s < escape; ++s)
        if (count[s]) ranked[used++] = (Rank){(uint16_t)s, count[s]};
    qsort(ranked, used, sizeof(ranked[0]), compare_rank);
    {
        unsigned keep = used, limit = used < KEEP ? used : KEEP;
        double best_cost = 1e300, head = 0, ln = log2((double)n);
        uint64_t esc0 = count[escape];
        uint64_t tail_count = 0;
        for (unsigned k = 0; k < used; ++k) tail_count += ranked[k].count;
        for (unsigned k = 0; k <= limit; ++k) {
            uint64_t e = esc0 + tail_count;
            double cost = head + 24.0 * k;
            if (e) cost += (double)e * (ln - log2((double)e) + 16.0) + 24.0;
            if (cost < best_cost && (k >= 1 || e == n)) { best_cost = cost; keep = k; }
            if (k < limit) {
                double c = ranked[k].count;
                head += c * (ln - log2(c));
                tail_count -= ranked[k].count;
            }
        }
        if (keep < 1) keep = 1;
        for (unsigned k = keep; k < used; ++k) {
            unsigned s = ranked[k].symbol;
            count[escape] += count[s];
            count[s] = 0;
        }
    }
    int extra = SLOTS;
    unsigned most = 0;
    for (unsigned s = 0; s <= escape; ++s) {
        if (!count[s]) continue;
        unsigned f = (unsigned)(((uint64_t)count[s] * SLOTS + n / 2) / n);
        freq[s] = f ? f : 1;
        extra -= freq[s];
        if (freq[s] > freq[most]) most = s;
    }
    while (extra < 0) {
        uint64_t reducible = 0;
        for (unsigned s = 0; s <= escape; ++s) if (freq[s] > 1) reducible += freq[s] - 1u;
        if (!reducible) abort();
        uint64_t need = (uint64_t)(-extra);
        for (unsigned s = 0; s <= escape && extra < 0; ++s) {
            if (freq[s] <= 1) continue;
            uint64_t d = ((freq[s] - 1u) * need + reducible - 1) / reducible;
            if (d > (uint64_t)(-extra)) d = (uint64_t)(-extra);
            freq[s] -= (uint16_t)d;
            extra += (int)d;
        }
    }
    most = 0;
    for (unsigned s = 0; s <= escape; ++s) if (freq[s] > freq[most]) most = s;
    freq[most] += extra;

    uint8_t book[6 * (KEEP + 2)];
    unsigned sum = 0, entries = 0, book_size = 0;
    int prev = -1;
    for (unsigned s = 0; s <= escape; ++s) {
        if (!freq[s]) continue;
        start[s] = sum;
        sum += freq[s];
        book_size += put_varint(book + book_size, (unsigned)((int)s - prev - 1));
        prev = (int)s;
        ++entries;
    }
    unsigned seen = 0;
    for (unsigned s = 0; s <= escape; ++s) {
        if (!freq[s]) continue;
        if (++seen < entries) book_size += put_varint(book + book_size, freq[s] - 1u);
    }
    if (sum != SLOTS) abort();
    if (entries < 2) goto done;

    {
        uint16_t *words = malloc(2 * BLOCK * sizeof(uint16_t)), *escapes = malloc(BLOCK * sizeof(uint16_t));
        if (!words || !escapes) abort();
        uint16_t *tail = words + 2 * BLOCK, *literal = escapes + BLOCK;
        uint32_t state[LANES];
        for (unsigned l = 0; l < LANES; ++l) state[l] = 1 << 16;
        for (unsigned i = n; i-- > 0;) {
            unsigned s = in[i];
            if (s == escape || !freq[s]) { *--literal = (uint16_t)s; s = escape; }
            unsigned f = freq[s], l = i % LANES;
            uint32_t v = state[l];
            if (v >= (uint64_t)f << (32 - SCALE)) { *--tail = (uint16_t)v; v >>= 16; }
            state[l] = (v / f) * SLOTS + v % f + start[s];
        }
        size_t nw = words + 2 * BLOCK - tail, ne = escapes + BLOCK - literal;
        size_t bytes = 1 + 8 + book_size + sizeof(state) + 2 * (nw + ne) + 2;
        if (bytes < best && nw < 65536) {
            out[0] = ANS;
            put16(out + 1, (uint16_t)book_size);
            put16(out + 3, (uint16_t)(entries | ((escape != ESC) << 15)));
            put16(out + 5, (uint16_t)nw);
            put16(out + 7, (uint16_t)ne);
            memcpy(out + 9, book, book_size);
            uint8_t *body = out + 9 + book_size;
            memcpy(body, state, sizeof(state));
            body += sizeof(state);
            memcpy(body, tail, 2 * nw);
            memcpy(body + 2 * nw, literal, 2 * ne);
            put16(body + 2 * (nw + ne), 0);
            best = bytes;
            best_book = 9 + book_size;
        }
        free(words);
        free(escapes);
    }
done:
    free(count); free(freq); free(start); free(ranked);
    if (book_bytes) *book_bytes += best_book;
    return best;
}

typedef struct {
    uint64_t table[SLOTS];
    uint32_t symbols[KEEP + 1];
    unsigned wide, has_escape, split;
    const uint8_t *head, *word, *wend, *lit, *lend, *low;
    uint16_t *out;
} Plane;

static void split_finish(const Plane *P, unsigned n)
{
    unsigned bits = P->split, per_byte = 8 / bits, mask = (1 << bits) - 1, i = 0;
    const uint8_t *low = P->low;
    uint16_t *out = P->out;
#if VECTOR_ANS && defined(__BMI2__)
    __m128i shift = _mm_cvtsi32_si128(bits);
    uint64_t spread = UINT64_C(0x0101010101010101) * mask;
    for (; i + 16 <= n; i += 16) {
        const uint8_t *src = low + i / per_byte;
        uint64_t pk = bits == 1 ? u16(src) : bits == 2 ? u32(src) : u64(src);
        uint64_t a = _pdep_u64(pk, spread);
        uint64_t b = _pdep_u64(pk >> (8 * bits), spread);
        __m128i bytes = _mm_set_epi64x(b, a);
        __m256i hi = _mm256_loadu_si256((const __m256i *)(out + i));
        __m256i lo = _mm256_cvtepu8_epi16(bytes);
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_or_si256(_mm256_sll_epi16(hi, shift), lo));
    }
#endif
    for (; i < n; ++i)
        out[i] = (uint16_t)((out[i] << bits) | ((low[i / per_byte] >> ((i % per_byte) * bits)) & mask));
}

static int plane_inner(const uint8_t *in, size_t length, uint16_t *out, unsigned n, Plane *P)
{
    if (length == 0) return 0;
    if (in[0] == CONST) {
        if (length != 3) return 0;
        uint16_t val = u16(in + 1);
        for (unsigned i = 0; i < n; ++i) out[i] = val;
        return 1;
    }
    if (in[0] == RAW) {
        if (!n) return length == 1;
        if (length < 2 || (in[1] != 1 && in[1] != 2) || length != 2u + (size_t)n * in[1]) return 0;
        if (in[1] == 2) memcpy(out, in + 2, 2 * (size_t)n);
        else for (unsigned i = 0; i < n; ++i) out[i] = in[2 + i];
        return 1;
    }
    if (in[0] == BITMAP) {
        const uint8_t *bits = in + 1;
        if (length != (n + 7) / 8 + 1) return 0;
        unsigned i = 0;
#if VECTOR_ANS
        const __m512i ones = _mm512_set1_epi16(1);
        for (; i + 32 <= n; i += 32)
            _mm512_storeu_si512(out + i, _mm512_maskz_mov_epi16((__mmask32)u32(bits + i / 8), ones));
#endif
        for (; i < n; ++i) out[i] = (bits[i / 8] >> (i & 7)) & 1;
        return 1;
    }
    if (in[0] != ANS || length < 9 + 4 * LANES + 2) return 0;
    unsigned book_size = u16(in + 1);
    unsigned entries = u16(in + 3) & 32767, wide = u16(in + 3) >> 15;
    unsigned nw = u16(in + 5), ne = u16(in + 7);
    if (entries < 2 || entries > KEEP + 1 || ne > n ||
        length != 9 + book_size + 4 * LANES + 2 * ((size_t)nw + ne) + 2u) return 0;
    const uint8_t *bp = in + 9, *bend = in + 9 + book_size;
    unsigned sum = 0, has_escape = 0;
    int prev = -1;
    for (unsigned j = 0; j < entries; ++j) {
        unsigned d;
        if (!get_varint(&bp, bend, &d)) return 0;
        prev = prev + 1 + (int)d;
        if (prev > 65535 || (!wide && prev > ESC)) return 0;
        P->symbols[j] = (uint32_t)prev;
    }
    for (unsigned j = 0; j < entries; ++j) {
        unsigned f;
        if (j + 1 < entries) {
            if (!get_varint(&bp, bend, &f)) return 0;
            ++f;
            if (f >= SLOTS - sum) return 0;
        } else f = SLOTS - sum;
        unsigned s = P->symbols[j];
        uint64_t base = (uint64_t)s | (uint64_t)(f - 1) << 16;
        for (unsigned k = 0; k < f; ++k) P->table[sum + k] = base | (uint64_t)k << 32;
        sum += f;
        has_escape |= s == (wide ? UINT16_MAX : ESC);
    }
    if (bp != bend || sum != SLOTS) return 0;
    P->wide = wide;
    P->has_escape = has_escape;
    P->head = bend;
    P->word = bend + 4 * LANES;
    P->wend = P->word + 2 * nw;
    P->lit = P->wend;
    P->lend = P->lit + 2 * ne;
    P->out = out;
    return 2;
}

static int plane_begin(const uint8_t *in, size_t length, uint16_t *out, unsigned n, Plane *P)
{
    P->split = 0;
    P->out = out;
    if (length && in[0] == SPLIT) {
        if (length < 3 || (in[1] != 1 && in[1] != 2 && in[1] != 4)) return 0;
        unsigned bits = in[1], per_byte = 8 / bits;
        unsigned packed = (n + per_byte - 1) / per_byte;
        if (length <= 2 + packed || in[2] == SPLIT) return 0;
        int r = plane_inner(in + 2, length - 2 - packed, out, n, P);
        if (!r) return 0;
        P->split = bits;
        P->low = in + length - packed;
        P->out = out;
        if (r == 1) { split_finish(P, n); return 1; }
        return 2;
    }
    return plane_inner(in, length, out, n, P);
}

static int ans_run(Plane *const *Q, unsigned k, unsigned n)
{
    unsigned i = 0;
    uint32_t state[4][LANES];
#if VECTOR_ANS
    const __m512i mask = _mm512_set1_epi32(SLOTS - 1);
    const __m512i kmask = _mm512_set1_epi32(0xffff);
    const __m512i low = _mm512_set1_epi32(1 << 16);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    __m512i v[4];
    const uint8_t *word[4], *lit[4];
    for (unsigned d = 0; d < k; ++d) { v[d] = _mm512_loadu_si512(Q[d]->head); word[d] = Q[d]->word; lit[d] = Q[d]->lit; }
    for (; i + LANES <= n; i += LANES) {
        for (unsigned d = 0; d < k; ++d) {
            Plane *P = Q[d];
            __m512i slot = _mm512_and_si512(v[d], mask);
            __m512i ga = _mm512_i32gather_epi64(_mm512_castsi512_si256(slot), (const void *)P->table, 8);
            __m512i gb = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(slot, 1), (const void *)P->table, 8);
            __m512i lo = _mm512_permutex2var_epi32(ga, even, gb);
            __m512i item = _mm512_permutex2var_epi32(ga, odd, gb);
            __m512i f = _mm512_add_epi32(one, _mm512_srli_epi32(lo, 16));
            __m512i sym = _mm512_and_si512(lo, kmask);
            if (P->has_escape) {
                __mmask16 m = _mm512_cmpeq_epi32_mask(sym, _mm512_set1_epi32(P->wide ? UINT16_MAX : ESC));
                unsigned c = __builtin_popcount((unsigned)m);
                if ((size_t)(P->lend - lit[d]) < 2 * c) return 0;
                __m256i raw = _mm256_maskz_expandloadu_epi16(m, lit[d]);
                lit[d] += 2 * c;
                sym = _mm512_mask_mov_epi32(sym, m, _mm512_cvtepu16_epi32(raw));
            }
            _mm256_storeu_si256((__m256i *)(P->out + i), _mm512_cvtepi32_epi16(sym));
            __m512i nv = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srli_epi32(v[d], SCALE)), item);
            __mmask16 m = _mm512_cmplt_epu32_mask(nv, low);
            unsigned c = __builtin_popcount((unsigned)m);
            if ((size_t)(P->wend - word[d]) < 2 * c) return 0;
            __m256i fill = _mm256_maskz_expandloadu_epi16(m, word[d]);
            word[d] += 2 * c;
            v[d] = _mm512_mask_or_epi32(nv, m, _mm512_slli_epi32(nv, 16), _mm512_cvtepu16_epi32(fill));
        }
    }
    for (unsigned d = 0; d < k; ++d) { _mm512_storeu_si512(state[d], v[d]); Q[d]->word = word[d]; Q[d]->lit = lit[d]; }
#else
    for (unsigned d = 0; d < k; ++d) memcpy(state[d], Q[d]->head, sizeof(state[d]));
#endif
    for (unsigned d = 0; d < k; ++d) {
        Plane *P = Q[d];
        const uint8_t *word = P->word, *literal = P->lit;
        for (unsigned j = i; j < n; ++j) {
            unsigned l = j % LANES;
            uint64_t item = P->table[state[d][l] & (SLOTS - 1)];
            unsigned s = (unsigned)(item & 0xffff);
            if (P->has_escape && s == (P->wide ? UINT16_MAX : ESC)) {
                if (literal == P->lend) return 0;
                s = u16(literal);
                literal += 2;
            }
            P->out[j] = (uint16_t)s;
            uint32_t f = (uint32_t)((item >> 16) & 0xffff) + 1;
            uint32_t v2 = f * (state[d][l] >> SCALE) + (uint32_t)(item >> 32);
            if (v2 < (1 << 16)) {
                if (word == P->wend) return 0;
                v2 = (v2 << 16) | u16(word);
                word += 2;
            }
            state[d][l] = v2;
        }
        for (unsigned l = 0; l < LANES; ++l)
            if (state[d][l] != (1 << 16)) return 0;
        if (word != P->wend || literal != P->lend) return 0;
        if (P->split) split_finish(P, n);
    }
    return 1;
}

static int decode_plane(const uint8_t *in, size_t length, uint16_t *out, unsigned n)
{
    Plane P;
    int r = plane_begin(in, length, out, n, &P);
    if (r != 2) return r;
    Plane *q = &P;
    return ans_run(&q, 1, n);
}

static size_t encode_plane(uint8_t *out, const uint16_t *values, unsigned n, int split, uint64_t *book)
{
    uint64_t b0 = 0;
    size_t best = encode_symbols(out, values, n, &b0);
    if (!split) { *book += b0; return best; }
    uint16_t *high = malloc(BLOCK * sizeof(uint16_t));
    uint8_t *candidate = malloc(2 * BLOCK + 128);
    if (!high || !candidate) abort();
    for (unsigned bits = 1; bits <= 4; bits *= 2) {
        unsigned per_byte = 8 / bits, tail = (n + per_byte - 1) / per_byte;
        for (unsigned i = 0; i < n; ++i) high[i] = values[i] >> bits;
        uint64_t b1 = 0;
        size_t head = encode_symbols(candidate, high, n, &b1);
        if (candidate[0] == SPLIT || 2 + head + tail >= best) continue;
        out[0] = SPLIT;
        out[1] = (uint8_t)bits;
        memcpy(out + 2, candidate, head);
        uint8_t *low = out + 2 + head;
        memset(low, 0, tail);
        unsigned mask = (1 << bits) - 1;
        for (unsigned i = 0; i < n; ++i) low[i / per_byte] |= (uint8_t)((values[i] & mask) << ((i % per_byte) * bits));
        best = 2 + head + tail;
        b0 = b1 + 2;
    }
    free(high);
    free(candidate);
    *book += b0;
    return best;
}

static uint16_t zz(uint16_t d) { return (uint16_t)((d << 1) ^ -(int)(d >> 15)); }
static uint16_t unzz(uint16_t z) { return (uint16_t)((z >> 1) ^ -(int)(z & 1)); }

enum { BIGDT = 65535 };
enum { MAXCTX = 48 };
static const unsigned NCTX[7] = {1, 4, 6, 3, 2, 24, 48};

enum { PMAP = 1 << 21 };
static _Thread_local unsigned pgen;
#ifdef _WIN32
static _Thread_local uint8_t pmap[PMAP];
static void pmap_next(void)
{
    if (++pgen >= 64) { memset(pmap, 0, PMAP); pgen = 1; }
}
#else
static _Thread_local uint8_t *pmap;
static pthread_key_t pmap_key;
static pthread_once_t pmap_once = PTHREAD_ONCE_INIT;

static void pmap_key_make(void) { pthread_key_create(&pmap_key, free); }

static void pmap_next(void)
{
    if (!pmap) {
        pthread_once(&pmap_once, pmap_key_make);
        pmap = calloc(PMAP, 1);
        if (!pmap) abort();
        pthread_setspecific(pmap_key, pmap);
        pgen = 0;
    }
    if (++pgen >= 64) { memset(pmap, 0, PMAP); pgen = 1; }
}
#endif

static inline unsigned pst(unsigned x, unsigned y)
{
    unsigned v = pmap[((y & 1023u) << 11) | (x & 2047u)];
    return (v >> 2) == pgen ? (v & 3) : 0;
}

static inline unsigned pix_ctx(unsigned pm, unsigned x, unsigned y, unsigned prev)
{
    unsigned self = pst(x, y), on = 0, off = 0, s;
    s = pst(x - 1, y); on += s == 2; off += s == 1;
    s = pst(x + 1, y); on += s == 2; off += s == 1;
    s = pst(x, y - 1); on += s == 2; off += s == 1;
    s = pst(x, y + 1); on += s == 2; off += s == 1;
    if (pm == 6) {
        s = pst(x - 1, y - 1); on += s == 2; off += s == 1;
        s = pst(x + 1, y - 1); on += s == 2; off += s == 1;
        s = pst(x - 1, y + 1); on += s == 2; off += s == 1;
        s = pst(x + 1, y + 1); on += s == 2; off += s == 1;
    }
    unsigned cls = on == off ? (on ? 3 : 0) : on > off ? 1 : 2;
    if (pm == 5) return (self * 4 + cls) * 2 + prev;
    return ((self * 4 + cls) * 2 + (on + off > 2)) * 2 + prev;
}

static inline void pix_set(unsigned x, unsigned y, unsigned p)
{
    pmap[((y & 1023u) << 11) | (x & 2047u)] = (uint8_t)((pgen << 2) | (p ? 2 : 1));
}

static size_t encode_pixpol(uint8_t *out, const Event *in, unsigned n, unsigned pm, uint16_t *sub, unsigned char *ctx, uint64_t *book)
{
    unsigned nc = NCTX[pm], cnt[MAXCTX] = {0}, off[MAXCTX], prev = 0;
    pmap_next();
    for (unsigned i = 0; i < n; ++i) {
        unsigned c = pix_ctx(pm, in[i].x, in[i].y, prev);
        ctx[i] = (unsigned char)c;
        ++cnt[c];
        prev = in[i].p & 1;
        pix_set(in[i].x, in[i].y, prev);
    }
    unsigned acc = 0;
    for (unsigned c = 0; c < nc; ++c) { off[c] = acc; acc += cnt[c]; }
    for (unsigned i = 0; i < n; ++i) sub[off[ctx[i]]++] = (uint16_t)(in[i].p & 1);
    uint8_t *body = malloc(2 * BLOCK + 64 * MAXCTX);
    if (!body) abort();
    size_t blen = 0, at = 1, lens[MAXCTX];
    unsigned base = 0;
    for (unsigned c = 0; c < nc; ++c) {
        lens[c] = cnt[c] ? encode_plane(body + blen, sub + base, cnt[c], 0, book) : 0;
        blen += lens[c];
        base += cnt[c];
    }
    out[0] = (uint8_t)pm;
    for (unsigned c = 0; c < nc; ++c) {
        at += put_varint(out + at, cnt[c]);
        if (cnt[c]) at += put_varint(out + at, (unsigned)lens[c]);
    }
    memcpy(out + at, body, blen);
    free(body);
    return at + blen;
}

static int decode_pixpol(const uint8_t *in, size_t length, const uint16_t *y, const uint16_t *x, uint16_t *p, uint16_t *scratch, unsigned n)
{
    unsigned pm = in[0], nc = NCTX[pm], cnt[MAXCTX], off[MAXCTX], used[MAXCTX], acc = 0;
    size_t lens[MAXCTX];
    const uint8_t *q = in + 1, *end = in + length;
    for (unsigned c = 0; c < nc; ++c) {
        unsigned v, l = 0;
        if (!get_varint(&q, end, &v) || v > n - acc) return 0;
        if (v && !get_varint(&q, end, &l)) return 0;
        cnt[c] = v; lens[c] = l; off[c] = acc; used[c] = 0; acc += v;
    }
    if (acc != n) return 0;
    for (unsigned c = 0; c < nc; ++c) {
        if (!cnt[c]) continue;
        if (lens[c] > (size_t)(end - q) || !decode_plane(q, lens[c], scratch + off[c], cnt[c])) return 0;
        q += lens[c];
    }
    if (q != end) return 0;
    pmap_next();
    unsigned prev = 0;
    for (unsigned i = 0; i < n; ++i) {
        unsigned c = pix_ctx(pm, x[i], y[i], prev);
        if (used[c] >= cnt[c]) return 0;
        unsigned v = scratch[off[c] + used[c]++];
        if (v > 1) return 0;
        p[i] = (uint16_t)v;
        prev = v;
        pix_set(x[i], y[i], v);
    }
    return 1;
}

static unsigned pctx(unsigned pm, unsigned i, const uint16_t *dt, const uint16_t *y, const uint16_t *x, unsigned prev_p)
{
    if (i == 0) return 0;
    unsigned same = dt[i] == 0 && y[i] == y[i - 1], gt = x[i] > x[i - 1];
    switch (pm) {
    case 1: return same ? 2 + prev_p : prev_p;
    case 2: return same ? 2 + 2 * prev_p + gt : prev_p;
    case 3: return same ? 1 + gt : 0;
    default: return same;
    }
}

static size_t encode_polarity(uint8_t *out, const Event *in, unsigned n, const uint16_t *dt, unsigned allow_x, uint64_t *book, uint64_t *ctx_events, int level)
{
    uint16_t *values = malloc(BLOCK * 2), *ys = malloc(BLOCK * 2), *xs = malloc(BLOCK * 2), *sub = malloc(BLOCK * 2);
    uint8_t *cand = malloc(2 * BLOCK + 64 * MAXCTX + 256);
    unsigned char *ctx = malloc(BLOCK);
    if (!values || !ys || !xs || !sub || !cand || !ctx) abort();
    for (unsigned i = 0; i < n; ++i) { values[i] = (uint16_t)in[i].p; ys[i] = in[i].y; xs[i] = in[i].x; }
    out[0] = 0;
    uint64_t bk = 0;
    size_t best = 1 + encode_plane(out + 1, values, n, 0, &bk);
    uint64_t best_book = bk;
    unsigned chosen = 0;
    int only = level <= 0 ? 0 : level >= 10 ? level - 10 : -1;
    for (unsigned pm = 1; pm <= 6; ++pm) {
        if ((only >= 0 && (unsigned)only != pm) || (pm >= 5 && level < 2) || ((pm == 2 || pm == 3 || pm >= 5) && !allow_x)) continue;
        if (pm >= 5) {
            uint64_t b = 0;
            size_t len = encode_pixpol(cand, in, n, pm, sub, ctx, &b);
            if (len < best) { best = len; memcpy(out, cand, len); best_book = b; chosen = pm; }
            continue;
        }
        if (n > 65535) continue;
        unsigned nc = NCTX[pm], cnt[MAXCTX] = {0}, off[MAXCTX];
        for (unsigned i = 0; i < n; ++i) ++cnt[ctx[i] = (unsigned char)pctx(pm, i, dt, ys, xs, i ? values[i - 1] : 0)];
        unsigned acc = 0;
        for (unsigned c = 0; c < nc; ++c) { off[c] = acc; acc += cnt[c]; }
        for (unsigned i = 0; i < n; ++i) sub[off[ctx[i]]++] = pm >= 3 ? values[i] ^ (i ? values[i - 1] : 0) : values[i];
        size_t at = 1 + 6 * (nc - 1);
        cand[0] = (uint8_t)pm;
        uint64_t b = 0;
        unsigned base = 0;
        for (unsigned c = 0; c < nc; ++c) {
            size_t len = encode_plane(cand + at, sub + base, cnt[c], 0, &b);
            if (c + 1 < nc) { put16(cand + 1 + 2 * c, (uint16_t)cnt[c]); put32(cand + 1 + 2 * (nc - 1) + 4 * c, (uint32_t)len); }
            at += len;
            base += cnt[c];
        }
        if (at < best) { best = at; memcpy(out, cand, at); best_book = b; chosen = pm; }
    }
    if (only == 0) { out[0] = 0; best = 1 + encode_plane(out + 1, values, n, 0, &best_book); chosen = 0; }
    free(values); free(ys); free(xs); free(sub); free(cand); free(ctx);
    *book += best_book;
    if (chosen) *ctx_events += n;
    return best;
}

static uint64_t take_bits(const uint64_t *bits, unsigned pos, unsigned k)
{
    if (!k) return 0;
    unsigned w = pos >> 6, sh = pos & 63;
    uint64_t v = bits[w] >> sh;
    if (sh) v |= bits[w + 1] << (64 - sh);
    return k == 64 ? v : v & ((UINT64_C(1) << k) - 1);
}

static uint64_t deposit(uint64_t v, uint64_t m)
{
#if defined(__BMI2__)
    return _pdep_u64(v, m);
#else
    uint64_t r = 0;
    for (uint64_t b = 1; m; b <<= 1) { if (v & b) r |= m & -m; m &= m - 1; }
    return r;
#endif
}

static int decode_polarity(const uint8_t *in, size_t length, const uint16_t *dt, const uint16_t *y, const uint16_t *x, uint16_t *p, uint16_t *scratch, unsigned n)
{
    if (length < 1) return 0;
    unsigned pm = in[0];
    if (pm == 0) return decode_plane(in + 1, length - 1, p, n);
    if (pm == 5 || pm == 6) return decode_pixpol(in, length, y, x, p, scratch, n);
    if (pm > 4) return 0;
    unsigned nc = NCTX[pm], cnt[MAXCTX], off[MAXCTX], acc = 0;
    size_t at = 1 + 6 * (nc - 1);
    if (length < at) return 0;
    for (unsigned c = 0; c < nc; ++c) {
        cnt[c] = c + 1 < nc ? u16(in + 1 + 2 * c) : n - acc;
        if (cnt[c] > n - acc) return 0;
        off[c] = acc;
        size_t len = c + 1 < nc ? u32(in + 1 + 2 * (nc - 1) + 4 * c) : length - at;
        if (len > length - at || !decode_plane(in + at, len, scratch + acc, cnt[c])) return 0;
        at += len;
        acc += cnt[c];
    }
    if (at != length) return 0;
    if (pm <= 2) {
        unsigned used[MAXCTX] = {0}, prev = 0;
        for (unsigned i = 0; i < n; ++i) {
            unsigned c = pctx(pm, i, dt, y, x, prev);
            if (used[c] >= cnt[c]) return 0;
            prev = p[i] = scratch[off[c] + used[c]++];
        }
        return 1;
    }
    static _Thread_local uint64_t bits[BLOCK / 64 + 2];
    memset(bits, 0, sizeof(bits));
    for (unsigned i = 0; i < n; ++i) {
        if (scratch[i] > 1) return 0;
        bits[i >> 6] |= (uint64_t)scratch[i] << (i & 63);
    }
    unsigned pos[MAXCTX];
    for (unsigned c = 0; c < nc; ++c) pos[c] = off[c];
    uint64_t carry = 0;
    for (unsigned i0 = 0; i0 < n; i0 += 64) {
        unsigned m = n - i0 < 64 ? n - i0 : 64;
        uint64_t S = 0, G = 0, valid = m == 64 ? ~UINT64_C(0) : (UINT64_C(1) << m) - 1;
        for (unsigned k = 0; k < m; ++k) {
            unsigned i = i0 + k;
            uint64_t s = i && dt[i] == 0 && y[i] == y[i - 1];
            uint64_t g = i && x[i] > x[i - 1];
            S |= s << k;
            G |= g << k;
        }
        uint64_t mask[3];
        mask[0] = ~S & valid;
        if (pm == 3) { mask[1] = S & ~G; mask[2] = S & G; }
        else mask[1] = S;
        uint64_t f = 0;
        for (unsigned c = 0; c < nc; ++c) {
            unsigned k = (unsigned)__builtin_popcountll(mask[c]);
            if (pos[c] + k > off[c] + cnt[c]) return 0;
            f |= deposit(take_bits(bits, pos[c], k), mask[c]);
            pos[c] += k;
        }
        f ^= f << 1; f ^= f << 2; f ^= f << 4; f ^= f << 8; f ^= f << 16; f ^= f << 32;
        f ^= -carry;
        carry = (f >> (m - 1)) & 1;
        for (unsigned k = 0; k < m; ++k) p[i0 + k] = (uint16_t)((f >> k) & 1);
    }
    for (unsigned c = 0; c < nc; ++c) if (pos[c] != off[c] + cnt[c]) return 0;
    return 1;
}

static size_t encode_packet(uint8_t *out, const Event *in, unsigned n, oes2_ledger *ledger, int level)
{
    uint16_t *values = malloc(BLOCK * 2), *dts = malloc(BLOCK * 2);
    uint8_t *candidate = malloc(2 * BLOCK + 128), *spatial = malloc(4 * BLOCK + 256);
    if (!values || !dts || !candidate || !spatial) abort();
    unsigned length[FIELDS] = {0}, xm = 0, ym = 0, polar_ok = 1;
    uint64_t t0 = in[0].t, prevt = t0, book = 0, cev = 0;
    size_t at;
    unsigned nbig = 0;
    for (unsigned i = 0; i < n; ++i) {
        uint64_t dt = in[i].t - prevt;
        dts[i] = dt < BIGDT ? (uint16_t)dt : BIGDT;
        nbig += dt >= BIGDT;
        prevt = in[i].t;
        polar_ok &= in[i].p == 0 || in[i].p == 1;
    }
    if (!polar_ok) goto literal;
    at = PHEAD;
    {
        size_t k = put_varint(out + at, nbig);
        prevt = t0;
        for (unsigned i = 0; i < n; ++i) {
            if (dts[i] == BIGDT) { put64(out + at + k, in[i].t - prevt); k += 8; }
            prevt = in[i].t;
        }
        length[TIME] = (unsigned)(k + encode_plane(out + at + k, dts, n, 0, &book));
    }
    at += length[TIME];

    uint64_t bx = 0, by = 0;
    for (unsigned mode = 0; mode < 4; ++mode) {
        uint16_t px = 0, py = 0, last[4096] = {0};
        for (unsigned i = 0; i < n; ++i) {
            Event e = in[i];
            unsigned key = (e.y & 2047) * 2 + (unsigned)e.p;
            unsigned pred = mode == 3 ? last[key] : mode == 1 || (mode == 2 && py == e.y) ? px : 0;
            values[i] = mode ? zz((uint16_t)(e.x - pred)) : e.x;
            last[key] = e.x;
            px = e.x;
            py = e.y;
        }
        uint64_t b = 0;
        size_t len = encode_plane(candidate, values, n, 1, &b);
        if (mode == 0 || len < length[X]) { length[X] = (unsigned)len; xm = mode; bx = b; memcpy(out + at, candidate, len); }
    }
    at += length[X];
    for (unsigned mode = 0; mode < 4; ++mode) {
        uint16_t py = 0;
        for (unsigned i = 0; i < n; ++i) {
            uint16_t y = in[i].y;
            if (mode == 1) values[i] = y ^ py;
            else if (mode == 2) values[i] = zz((uint16_t)(y - py));
            else if (mode == 3) values[i] = zz((uint16_t)(y - ((i && in[i].t == in[i - 1].t) ? py : 0)));
            else values[i] = y;
            py = y;
        }
        uint64_t b = 0;
        size_t len = encode_plane(candidate, values, n, 1, &b);
        if (mode == 0 || len < length[Y]) { length[Y] = (unsigned)len; ym = mode; by = b; memcpy(out + at, candidate, len); }
    }
    at += length[Y];

    uint8_t joint = 0;
    for (unsigned shape = 0; shape < 2; ++shape) {
        unsigned bits = 3 + shape, coarse = 11 - bits, i = 0;
        for (; i < n; ++i) {
            if ((in[i].x | in[i].y) >= 2048) break;
            values[i] = (uint16_t)(((in[i].y >> bits) << coarse) | (in[i].x >> bits));
        }
        if (i != n) break;
        uint64_t b = 0;
        size_t tile = encode_plane(spatial, values, n, 1, &b);
        unsigned mask = (1 << bits) - 1;
        for (unsigned k = 0; k < n; ++k) values[k] = (uint16_t)(((in[k].y & mask) << bits) | (in[k].x & mask));
        size_t fine = encode_plane(spatial + tile, values, n, 1, &b);
        if (tile + fine < (size_t)length[X] + length[Y]) {
            at -= length[X] + length[Y];
            memcpy(out + at, spatial, tile + fine);
            at += tile + fine;
            length[X] = (unsigned)tile;
            length[Y] = (unsigned)fine;
            joint = (uint8_t)(shape + 1);
            bx = b; by = 0;
        }
    }
    book += bx + by;
    length[P] = (unsigned)encode_polarity(out + at, in, n, dts, joint || xm != 3, &book, &cev, level);
    at += length[P];
    if (at >= 4 + (size_t)n * sizeof(Event)) goto literal;
    put16(out, (uint16_t)(n - 1));
    out[2] = MODEL;
    out[3] = (uint8_t)(xm | (ym << 2) | (joint << 4));
    put64(out + 4, t0);
    for (unsigned j = 0; j < FIELDS; ++j) {
        put32(out + 12 + 4 * j, length[j]);
        if (ledger) ledger->field[j] += length[j];
    }
    if (ledger) { ledger->overhead += PHEAD; ledger->book += book; ledger->pctx_events += cev; }
    free(values); free(dts); free(candidate); free(spatial);
    return at;

literal:
    free(values); free(dts); free(candidate); free(spatial);
    put16(out, (uint16_t)(n - 1));
    out[2] = LITERAL;
    out[3] = 0;
    for (unsigned i = 0; i < n; ++i) { Event e = in[i]; e.pad = 0; memcpy(out + 4 + 16 * (size_t)i, &e, 16); }
    if (ledger) { ledger->overhead += 4 + (size_t)n * sizeof(Event); ledger->literals += n; }
    return 4 + (size_t)n * sizeof(Event);
}

int oes2_decode_block(const uint8_t *packet, size_t length, Event *out, unsigned n)
{
    if (length < 4 || u16(packet) + 1u != n || n > BLOCK || n == 0) return 0;
    if (packet[2] == LITERAL) {
        if (length != 4 + (size_t)n * sizeof(Event)) return 0;
        memcpy(out, packet + 4, (size_t)n * sizeof(Event));
        return 1;
    }
    if (packet[2] != MODEL || length < PHEAD) return 0;
    static _Thread_local uint16_t fields[FIELDS + 1][BLOCK];
    int ok = 0;
    unsigned nbig = 0;
    const uint8_t *big = NULL;
    size_t at = PHEAD, plen[FIELDS], pat[FIELDS];
    static _Thread_local Plane planes[4];
    Plane *Q[4];
    unsigned k = 0, p_done = 0;
    for (unsigned j = 0; j < FIELDS; ++j) {
        plen[j] = u32(packet + 12 + 4 * j);
        pat[j] = at;
        if (plen[j] > length - at) goto out;
        const uint8_t *q = packet + at, *qe = q + plen[j];
        if (j == TIME) {
            if (!get_varint(&q, qe, &nbig) || nbig > n || (size_t)(qe - q) < 8 * (size_t)nbig) goto out;
            big = q;
            q += 8 * (size_t)nbig;
        } else if (j == P) {
            if (!plen[j] || packet[at] != 0) { at += plen[j]; continue; }
            ++q;
            p_done = 1;
        }
        int r = plane_begin(q, (size_t)(qe - q), fields[j], n, &planes[k]);
        if (!r) goto out;
        if (r == 2) { Q[k] = &planes[k]; ++k; }
        at += plen[j];
    }
    if (k && !ans_run(Q, k, n)) goto out;
    if (at != length) goto out;
    {
        uint16_t *dt = fields[TIME], *xs = fields[X], *ys = fields[Y], *ps = fields[P];
        uint64_t time = u64(packet + 4);
        unsigned xm = packet[3] & 3, ym = (packet[3] >> 2) & 3, joint = packet[3] >> 4;
        if (joint > 2) goto out;
        if (joint) {
            unsigned bits = 2 + joint, coarse = 11 - bits;
            unsigned lowmask = (1 << bits) - 1, tilemask = (1 << coarse) - 1;
            for (unsigned i = 0; i < n; ++i) {
                unsigned tile = xs[i], local = ys[i];
                xs[i] = (uint16_t)(((tile & tilemask) << bits) | (local & lowmask));
                ys[i] = (uint16_t)(((tile >> coarse) << bits) | (local >> bits));
            }
            xm = ym = 0;
        }
        uint16_t py = 0;
        if (ym == 1) for (unsigned i = 0; i < n; ++i) ys[i] = (py ^= ys[i]);
        else if (ym == 2) for (unsigned i = 0; i < n; ++i) ys[i] = (py += unzz(ys[i]));
        else if (ym == 3) for (unsigned i = 0; i < n; ++i) ys[i] = (py = (uint16_t)((dt[i] ? 0 : py) + unzz(ys[i])));
        unsigned pm = plen[P] ? packet[pat[P]] : 0;
        if ((pm == 2 || pm == 3 || pm >= 5) && xm == 3) goto out;
        int x_first = pm == 2 || pm == 3 || pm >= 5;
        for (int pass = 0; pass < 2; ++pass) {
            if ((pass == 0) == x_first) {
                uint16_t px = 0;
                py = 0;
                if (xm == 1) for (unsigned i = 0; i < n; ++i) xs[i] = (px += unzz(xs[i]));
                else if (xm == 2) for (unsigned i = 0; i < n; ++i) { uint16_t y = ys[i]; xs[i] = (px = (uint16_t)((y == py ? px : 0) + unzz(xs[i]))); py = y; }
                else if (xm == 3) {
                    uint16_t last[4096] = {0};
                    for (unsigned i = 0; i < n; ++i) { unsigned key = (ys[i] & 2047) * 2 + (ps[i] & 1); xs[i] = (last[key] += unzz(xs[i])); }
                }
            } else if (!p_done && !decode_polarity(packet + pat[P], plen[P], dt, ys, xs, ps, fields[FIELDS], n)) goto out;
        }
        unsigned i = 0;
        if (nbig) {
            unsigned used = 0;
            dt[0] = 0;
            for (; i < n; ++i) {
                if (dt[i] == BIGDT) { if (used == nbig) goto out; time += u64(big + 8 * (size_t)used++); }
                else time += dt[i];
                out[i] = (Event){xs[i], ys[i], (int16_t)ps[i], 0, time};
            }
            if (used != nbig) goto out;
        }
#if VECTOR_ANS
        const __m512i prev1 = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
        const __m512i prev2 = _mm512_setr_epi64(0, 0, 0, 1, 2, 3, 4, 5);
        const __m512i prev4 = _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 2, 3);
        const __m512i front = _mm512_setr_epi64(8, 0, 9, 1, 10, 2, 11, 3);
        const __m512i back = _mm512_setr_epi64(12, 4, 13, 5, 14, 6, 15, 7);
        dt[0] = 0;
        for (; i + 8 <= n; i += 8) {
            __m512i t = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i *)(dt + i)));
            t = _mm512_add_epi64(t, _mm512_maskz_permutexvar_epi64(0xfe, prev1, t));
            t = _mm512_add_epi64(t, _mm512_maskz_permutexvar_epi64(0xfc, prev2, t));
            t = _mm512_add_epi64(t, _mm512_maskz_permutexvar_epi64(0xf0, prev4, t));
            t = _mm512_add_epi64(t, _mm512_set1_epi64((long long)time));
            time = (uint64_t)_mm_extract_epi64(_mm512_extracti32x4_epi32(t, 3), 1);
            __m512i x = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i *)(xs + i)));
            __m512i y = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i *)(ys + i)));
            __m512i p = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i *)(ps + i)));
            __m512i a = _mm512_or_si512(x, _mm512_slli_epi64(y, 16));
            a = _mm512_or_si512(a, _mm512_slli_epi64(p, 32));
            _mm512_storeu_si512(out + i, _mm512_permutex2var_epi64(t, front, a));
            _mm512_storeu_si512(out + i + 4, _mm512_permutex2var_epi64(t, back, a));
        }
#else
        dt[0] = 0;
#endif
        for (; i < n; ++i) {
            time += dt[i];
            out[i] = (Event){xs[i], ys[i], (int16_t)ps[i], 0, time};
        }
        ok = 1;
    }
out:
    return ok;
}

size_t oes2_bound(size_t n)
{
    size_t blocks = (n + BLOCK - 1) / BLOCK;
    return HEAD + DIRE * blocks + blocks * (OES2_MAX_PACKET);
}

size_t oes2_encode_block(const Event *in, unsigned n, uint8_t *out, oes2_ledger *ledger, int level)
{
    return encode_packet(out, in, n, ledger, level);
}

size_t oes2_encode(const Event *in, size_t n, uint32_t width, uint32_t height, uint8_t *wire, oes2_ledger *ledger, int level)
{
    size_t blocks = (n + BLOCK - 1) / BLOCK;
    uint32_t mono = 1;
    for (size_t i = 1; i < n; ++i) mono &= in[i].t >= in[i - 1].t;
    memcpy(wire, "OESTORE3", 8);
    put64(wire + 8, n);
    put32(wire + 16, width);
    put32(wire + 20, height);
    put32(wire + 32, mono);
    put32(wire + 36, 0);
    size_t base = HEAD + DIRE * blocks;
    uint8_t *slots = malloc(blocks ? blocks * (size_t)OES2_MAX_PACKET : 1);
    size_t *len = malloc((blocks ? blocks : 1) * sizeof(size_t));
    oes2_ledger *part = calloc(blocks ? blocks : 1, sizeof(oes2_ledger));
    if (!slots || !len || !part) abort();
    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t b = 0; b < blocks; ++b) {
        unsigned m = (unsigned)(n - b * BLOCK < BLOCK ? n - b * BLOCK : BLOCK);
        len[b] = encode_packet(slots + b * (size_t)OES2_MAX_PACKET, in + b * BLOCK, m, &part[b], level);
    }
    size_t at = base;
    for (size_t b = 0; b < blocks; ++b) {
        put64(wire + HEAD + DIRE * b, at);
        put64(wire + HEAD + DIRE * b + 8, in[b * BLOCK].t);
        memcpy(wire + at, slots + b * (size_t)OES2_MAX_PACKET, len[b]);
        at += len[b];
        if (ledger) {
            for (unsigned j = 0; j < FIELDS; ++j) ledger->field[j] += part[b].field[j];
            ledger->book += part[b].book;
            ledger->overhead += part[b].overhead + DIRE;
            ledger->literals += part[b].literals;
            ledger->pctx_events += part[b].pctx_events;
        }
    }
    if (ledger) ledger->overhead += HEAD;
    put64(wire + 24, at);
    free(slots); free(len); free(part);
    return at;
}

int oes2_check(const uint8_t *wire, size_t size, uint64_t *n, uint32_t *width, uint32_t *height, uint64_t *blocks)
{
    if (size < HEAD || memcmp(wire, "OESTORE3", 8) || u64(wire + 24) != size) return 0;
    uint64_t m = u64(wire + 8), nb = (m + BLOCK - 1) / BLOCK;
    if (nb > (size - HEAD) / DIRE) return 0;
    uint64_t prev = HEAD + DIRE * nb;
    for (uint64_t b = 0; b < nb; ++b) {
        uint64_t off = u64(wire + HEAD + DIRE * b);
        if (off >= size || (b ? off <= prev : off != prev)) return 0;
        prev = off;
    }
    if (!nb && size != HEAD) return 0;
    *n = m; *width = u32(wire + 16); *height = u32(wire + 20); *blocks = nb;
    return 1;
}

uint64_t oes2_block_offset(const uint8_t *wire, uint64_t b) { return u64(wire + HEAD + DIRE * b); }

uint64_t oes2_block_t0(const uint8_t *wire, uint64_t b) { return u64(wire + HEAD + DIRE * b + 8); }

int oes2_decode_range(const uint8_t *wire, size_t size, uint64_t b0, uint64_t b1, Event *out, unsigned workers)
{
    uint64_t n = u64(wire + 8), nb = (n + BLOCK - 1) / BLOCK;
    if (b1 > nb || b0 > b1) return 0;
    int ok = 1;
    (void)workers;
    #pragma omp parallel for num_threads(workers ? workers : 1) schedule(static) reduction(&:ok)
    for (uint64_t b = b0; b < b1; ++b) {
        size_t at = u64(wire + HEAD + DIRE * b);
        size_t end = b + 1 == nb ? size : u64(wire + HEAD + DIRE * (b + 1));
        unsigned m = (unsigned)(n - b * BLOCK < BLOCK ? n - b * BLOCK : BLOCK);
        ok &= oes2_decode_block(wire + at, end - at, out + (b - b0) * BLOCK, m);
    }
    return ok;
}

int oes2_decode(const uint8_t *wire, size_t size, Event *out, unsigned workers)
{
    uint64_t n = u64(wire + 8);
    return oes2_decode_range(wire, size, 0, (n + BLOCK - 1) / BLOCK, out, workers);
}
