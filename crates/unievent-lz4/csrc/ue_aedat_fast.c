#define _GNU_SOURCE 1
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <immintrin.h>

typedef struct { uint16_t x; uint16_t y; int16_t p; int16_t pad; int64_t t; } cd_t;
typedef struct { uint64_t off; uint32_t size; int64_t elements; } pk_t;
typedef struct { int64_t first_t; int64_t last_t; uint64_t actual_n; uint64_t zero_offs; uint32_t status; uint32_t flags; } pkt_meta_t;

static inline uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline int16_t  rdi16(const uint8_t *p) { int16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline int32_t  rdi32(const uint8_t *p) { int32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline int64_t  rdi64(const uint8_t *p) { int64_t v; memcpy(&v, p, 8); return v; }
static inline void     wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static inline __m128i  ld128(const uint8_t *p) { return _mm_loadu_si128((const __m128i *)p); }
static inline void     st128(uint8_t *p, __m128i v) { _mm_storeu_si128((__m128i *)p, v); }
static const __mmask16 KM16[16] = {
    0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F,
    0x00FF, 0x01FF, 0x03FF, 0x07FF, 0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF
};
static inline uint32_t rotl32(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }

static uint32_t xxh32(const uint8_t *p, size_t len, uint32_t seed) {
    const uint32_t P1 = 2654435761U, P2 = 2246822519U, P3 = 3266489917U, P4 = 668265263U, P5 = 374761393U;
    const uint8_t *end = p + len;
    uint32_t h;
    if (len >= 16) {
        const uint8_t *lim = end - 16;
        uint32_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        do {
            v1 = rotl32(v1 + rd32(p) * P2, 13) * P1; p += 4;
            v2 = rotl32(v2 + rd32(p) * P2, 13) * P1; p += 4;
            v3 = rotl32(v3 + rd32(p) * P2, 13) * P1; p += 4;
            v4 = rotl32(v4 + rd32(p) * P2, 13) * P1; p += 4;
        } while (p <= lim);
        h = rotl32(v1, 1) + rotl32(v2, 7) + rotl32(v3, 12) + rotl32(v4, 18);
    } else {
        h = seed + P5;
    }
    h += (uint32_t)len;
    while (p + 4 <= end) { h = rotl32(h + rd32(p) * P3, 17) * P4; p += 4; }
    while (p < end) { h = rotl32(h + (*p++) * P5, 11) * P1; }
    h ^= h >> 15; h *= P2;
    h ^= h >> 13; h *= P3;
    h ^= h >> 16;
    return h;
}
static int pread_full(int fd, uint8_t *buf, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, buf + done, n - done, (off_t)(off + done));
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}
typedef struct {
    const uint8_t *b;
    size_t len;
    size_t pos;
    size_t vt;
    size_t vt_len;
} fb_table_t;

static int fb_table_at(const uint8_t *b, size_t len, size_t pos, fb_table_t *t) {
    if (pos + 4 > len) return 0;
    int32_t rel = rdi32(b + pos);
    int64_t vt = (int64_t)pos - (int64_t)rel;
    if (vt < 0 || (size_t)vt + 4 > len) return 0;
    uint16_t vt_len = rd16(b + (size_t)vt);
    if (vt_len < 4 || (size_t)vt + vt_len > len) return 0;
    t->b = b; t->len = len; t->pos = pos; t->vt = (size_t)vt; t->vt_len = vt_len;
    return 1;
}

static int fb_root(const uint8_t *b, size_t len, fb_table_t *t) {
    if (len < 8) return 0;
    return fb_table_at(b, len, rd32(b), t);
}

static int fb_field(const fb_table_t *t, size_t id, size_t *out_pos) {
    size_t o = 4 + 2 * id;
    if (o + 2 > t->vt_len) return 0;
    uint16_t off = rd16(t->b + t->vt + o);
    if (!off) return 0;
    size_t p = t->pos + off;
    if (p > t->len) return 0;
    *out_pos = p;
    return 1;
}
static int fb_vector(const fb_table_t *t, size_t id, size_t *elem0, size_t *count) {
    size_t p;
    if (!fb_field(t, id, &p)) { *elem0 = 0; *count = 0; return 1; }
    if (p + 4 > t->len) return 0;
    size_t v = p + rd32(t->b + p);
    if (v + 4 > t->len) return 0;
    *count = rd32(t->b + v);
    *elem0 = v + 4;
    return 1;
}
static int events_vec_prefix(const uint8_t *b, size_t avail, size_t cap,
                             size_t *start, size_t *n, uint32_t *out_fb_sz) {
    if (avail < 12) return 0;
    uint32_t sz = rd32(b);
    if (sz < 8 || (size_t)sz + 4 > cap) return 0;
    const uint8_t *fb = b + 4;
    size_t fb_avail = avail - 4;
    if (fb_avail < 8 || memcmp(fb + 4, "EVTS", 4) != 0) return 0;
    fb_table_t root;
    if (!fb_root(fb, fb_avail, &root)) return 0;
    size_t e0 = 0, cnt = 0;
    if (!fb_vector(&root, 0, &e0, &cnt)) return 0;
    if (cnt > 0 && (e0 > sz || cnt > (sz - e0) / 16)) return 0;
    *start = 4 + e0;
    *n = cnt;
    *out_fb_sz = sz;
    return 1;
}
static __attribute__((noinline)) int decode_one_slow(
    const uint8_t **pip, const uint8_t *iend,
    uint8_t **pop, uint8_t *oend, const uint8_t *lowPrefix, uint64_t *zeros)
{
    const uint8_t *ip = *pip;
    uint8_t *op = *pop;
    if (ip >= iend) return 0;
    uint32_t tok = *ip++;
    size_t ll = tok >> 4;
    if (ll == 15) {
        uint8_t b;
        do { if (ip >= iend) return -1; b = *ip++; ll += b; } while (b == 255);
    }
    if ((size_t)(iend - ip) < ll || (size_t)(oend - op) < ll) return -1;
    memcpy(op, ip, ll);
    ip += ll; op += ll;
    if (ip == iend) { *pip = ip; *pop = op; return 0; }
    if ((size_t)(iend - ip) < 2) return -1;
    size_t off = rd16(ip); ip += 2;
    size_t ml = tok & 15;
    if (ml == 15) {
        uint8_t b;
        do { if (ip >= iend) return -1; b = *ip++; ml += b; } while (b == 255);
    }
    ml += 4;
    if ((size_t)(oend - op) < ml) return -1;
    if (off == 0) {
        memset(op, 0, ml);
        op += ml;
        if (zeros) (*zeros)++;
        *pip = ip; *pop = op;
        return 1;
    }
    if (off > (size_t)(op - lowPrefix)) return -1;
    const uint8_t *m = op - off;
    if (off >= ml) memcpy(op, m, ml);
    else for (size_t k = 0; k < ml; k++) op[k] = m[k];
    op += ml;
    *pip = ip; *pop = op;
    return 1;
}
static __attribute__((noinline)) uint32_t conv_avx512_fast(
    const uint8_t *r, size_t n, cd_t *d, uint32_t kk, int64_t *last_t, int use_nt)
{
    size_t i = 0;
    uint32_t sgn_sc = 0, flg_sc = 0;
    uint64_t pol_sc = 0;
    int reg = 0;
    int64_t prev = *last_t;
    uint32_t bits = 0;

    const __m512i shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(8, 9, 10, 11, 12, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7));
    const __m512i one  = _mm512_broadcast_i32x4(_mm_setr_epi16(-1, -1, 1, -1, -1, -1, -1, -1));
    const __m512i kv   = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)kk, 0));
    const __m512i sgnm = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)0x80008000U, 0));
    const __m512i flgm = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0, (int)0x80008000U, 0xFE));
    __m512i raw_or = _mm512_setzero_si512();
    __m512i add_or = _mm512_setzero_si512();
    const __mmask8 tm = 0x55;
    __mmask8 bad_t = 0;
    int can_nt = use_nt && (((uintptr_t)d & 15U) == 0);

    if (can_nt) {
        while (i < n && ((uintptr_t)(d + i) & 63U)) {
            int64_t t = rdi64(r + 16 * i);
            uint64_t v = rd64(r + 16 * i + 8);
            uint32_t xy = (uint32_t)v;
            uint32_t xya = ((xy + kk) & 0xFFFFU) | (((xy >> 16) + (kk >> 16)) << 16);
            sgn_sc |= xy; flg_sc |= xya; pol_sc |= v;
            reg |= (t < prev); prev = t;
            d[i].x = (uint16_t)v; d[i].y = (uint16_t)(v >> 16);
            d[i].p = (int16_t)(((v >> 32) & 0xFFU) != 0); d[i].pad = 0; d[i].t = t;
            i++;
        }
    }
    __m512i prevt = _mm512_set1_epi64(prev);
    if (can_nt) {
        for (; i + 8 <= n; i += 8) {
            __m512i a0 = _mm512_loadu_si512(r + 16 * i);
            __m512i a1 = _mm512_loadu_si512(r + 16 * (i + 4));
            __m512i s0 = _mm512_min_epu16(_mm512_shuffle_epi8(a0, shuf), one);
            __m512i s1 = _mm512_min_epu16(_mm512_shuffle_epi8(a1, shuf), one);
            raw_or = _mm512_or_si512(raw_or, _mm512_or_si512(a0, a1));
            add_or = _mm512_or_si512(add_or, _mm512_or_si512(_mm512_add_epi16(a0, kv), _mm512_add_epi16(a1, kv)));
            __m512i pt0 = _mm512_alignr_epi64(a0, prevt, 6);
            __m512i pt1 = _mm512_alignr_epi64(a1, a0, 6);
            bad_t |= _mm512_mask_cmplt_epi64_mask(tm, a0, pt0);
            bad_t |= _mm512_mask_cmplt_epi64_mask(tm, a1, pt1);
            prevt = a1;
            _mm512_stream_si512((void *)(d + i), s0);
            _mm512_stream_si512((void *)(d + i + 4), s1);
        }
        for (; i + 4 <= n; i += 4) {
            __m512i a = _mm512_loadu_si512(r + 16 * i);
            __m512i s = _mm512_min_epu16(_mm512_shuffle_epi8(a, shuf), one);
            raw_or = _mm512_or_si512(raw_or, a);
            add_or = _mm512_or_si512(add_or, _mm512_add_epi16(a, kv));
            __m512i pt = _mm512_alignr_epi64(a, prevt, 6);
            bad_t |= _mm512_mask_cmplt_epi64_mask(tm, a, pt);
            prevt = a;
            _mm512_stream_si512((void *)(d + i), s);
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            __m512i a = _mm512_loadu_si512(r + 16 * i);
            __m512i s = _mm512_min_epu16(_mm512_shuffle_epi8(a, shuf), one);
            raw_or = _mm512_or_si512(raw_or, a);
            add_or = _mm512_or_si512(add_or, _mm512_add_epi16(a, kv));
            __m512i pt = _mm512_alignr_epi64(a, prevt, 6);
            bad_t |= _mm512_mask_cmplt_epi64_mask(tm, a, pt);
            prevt = a;
            _mm512_storeu_si512((void *)(d + i), s);
        }
    }
    if (i > 0) prev = rdi64(r + 16 * (i - 1));
    reg |= (bad_t != 0);
    if (_mm512_test_epi32_mask(raw_or, sgnm)) bits |= 1U;
    if (_mm512_test_epi32_mask(_mm512_or_si512(raw_or, add_or), flgm)) bits |= 2U;
    for (; i < n; i++) {
        int64_t t = rdi64(r + 16 * i);
        uint64_t v = rd64(r + 16 * i + 8);
        uint32_t xy = (uint32_t)v;
        uint32_t xya = ((xy + kk) & 0xFFFFU) | (((xy >> 16) + (kk >> 16)) << 16);
        sgn_sc |= xy; flg_sc |= xya; pol_sc |= v;
        reg |= (t < prev); prev = t;
        d[i].x = (uint16_t)v; d[i].y = (uint16_t)(v >> 16);
        d[i].p = (int16_t)(((v >> 32) & 0xFFU) != 0); d[i].pad = 0; d[i].t = t;
    }
    *last_t = prev;
    if (sgn_sc & 0x80008000U) bits |= 1U;
    if ((flg_sc & 0x80008000U) || (pol_sc & 0xFE00000000ULL)) bits |= 2U;
    if (reg) bits |= 4U;
    return bits;
}
typedef struct {
    size_t   pkt_idx;
    const uint8_t *raw, *raw_end;
    size_t   raw_at;
    int      linked;
    int      has_csize;
    uint64_t csize;
    size_t   max_blk;
    const uint8_t *ip, *iend, *ifast;
    uint8_t *out, *op, *oend, *ofast;
    const uint8_t *low;
    int      p64k;
    int      done;
    int      hdr_ok;
    int      direct_ok;
    uint32_t fb_sz;
    size_t   ev_start, ev_total, ev_emitted;
    int64_t  expected_n;
    int64_t  first_t, last_t;
    uint32_t flags;
    uint64_t zeros;
    cd_t    *dst;
} Stream;

static inline void stream_flush(Stream *s, uint32_t kk, int final, int use_nt) {
    size_t produced = (size_t)(s->op - s->out);
    if (!s->hdr_ok) {
        if (produced < 64 && !final) return;
        size_t st_off = 0, n = 0; uint32_t fsz = 0;
        if (events_vec_prefix(s->out, produced, (size_t)(s->oend - s->out), &st_off, &n, &fsz)) {
            s->hdr_ok = 1; s->ev_start = st_off; s->ev_total = n; s->fb_sz = fsz;
            s->direct_ok = (s->dst != NULL && s->expected_n >= 0 && (int64_t)n == s->expected_n);
        } else {
            if (final) s->done = -1;
            return;
        }
    }
    if (final) {

        if ((size_t)s->fb_sz + 4 > produced || s->ev_start + 16 * s->ev_total > produced) {
            s->done = -1;
            return;
        }
    }
    if (!s->direct_ok) return;
    if (produced <= s->ev_start) return;
    size_t avail = (produced - s->ev_start) / 16;
    if (avail > s->ev_total) avail = s->ev_total;
    if (!final) avail &= ~(size_t)3;
    if (avail > s->ev_emitted) {
        const uint8_t *src = s->out + s->ev_start + 16 * s->ev_emitted;
        if (s->ev_emitted == 0) s->first_t = rdi64(src);
        size_t cnt = avail - s->ev_emitted;
        s->flags |= conv_avx512_fast(src, cnt, s->dst + s->ev_emitted, kk, &s->last_t, use_nt);
        s->ev_emitted = avail;
    }
}

static inline int stream_next_block(Stream *s, uint32_t kk, int use_nt) {
    if (s->op > s->out) stream_flush(s, kk, 0, use_nt);
    for (;;) {
        if (s->raw_at + 4 > (size_t)(s->raw_end - s->raw)) { s->done = -1; return 0; }
        uint32_t w = rd32(s->raw + s->raw_at); s->raw_at += 4;
        if (!w) {
            if (s->has_csize && (uint64_t)(s->op - s->out) != s->csize) { s->done = -1; return 0; }
            s->done = 1;
            return 0;
        }
        uint32_t n = w & 0x7FFFFFFFU;
        if (n == 0 || n > s->max_blk || s->raw_at + n > (size_t)(s->raw_end - s->raw)) { s->done = -1; return 0; }
        if (w >> 31) {
            if ((size_t)(s->oend - s->op) < n) { s->done = -1; return 0; }
            memcpy(s->op, s->raw + s->raw_at, n);
            s->op += n; s->raw_at += n;
            stream_flush(s, kk, 0, use_nt);
            continue;
        }
        if ((size_t)(s->oend - s->op) < s->max_blk) { s->done = -1; return 0; }
        size_t o = (size_t)(s->op - s->out);
        size_t hist = s->linked ? (o < 65536 ? o : 65536) : 0;
        s->ip = s->raw + s->raw_at;
        s->iend = s->ip + n;
        s->ifast = n > 24 ? s->iend - 24 : s->ip;
        s->low = s->op - hist;
        s->p64k = (hist >= 65536);
        s->raw_at += n;
        return 1;
    }
}

static inline void stream_init(Stream *s, size_t pkt_idx, const uint8_t *raw, size_t len,
                               int64_t expected_n, uint8_t *out, size_t cap, cd_t *dst, uint32_t kk, int use_nt) {
    s->pkt_idx = pkt_idx;
    s->raw = raw; s->raw_end = raw ? raw + len : NULL;
    s->out = out; s->op = out; s->oend = out + cap;
    s->ofast = cap > 64 ? s->oend - 64 : out;
    s->done = 0; s->hdr_ok = 0; s->direct_ok = 0; s->fb_sz = 0;
    s->ev_start = 0; s->ev_total = 0; s->ev_emitted = 0;
    s->expected_n = expected_n;
    s->first_t = 0; s->last_t = INT64_MIN;
    s->flags = 0; s->zeros = 0; s->dst = dst;
    if (!raw || len < 7 || rd32(raw) != 0x184D2204U) { s->done = -1; return; }
    uint8_t flg = raw[4], bd = raw[5];
    if ((flg & 0xC0) != 0x40 || (flg & (0x10 | 0x04 | 0x02 | 0x01)) != 0 || (bd & 0x8F) != 0) {
        s->done = -1; return;
    }
    switch (bd >> 4) {
        case 4: s->max_blk = 64 << 10; break;
        case 5: s->max_blk = 256 << 10; break;
        case 6: s->max_blk = 1 << 20; break;
        case 7: s->max_blk = 4 << 20; break;
        default: s->done = -1; return;
    }
    s->has_csize = (flg & 0x08) != 0;
    size_t hc_pos = s->has_csize ? 14 : 6;
    if (hc_pos + 1 > len) { s->done = -1; return; }
    s->csize = s->has_csize ? rd64(raw + 6) : 0;
    if (((xxh32(raw + 4, hc_pos - 4, 0) >> 8) & 0xFFU) != raw[hc_pos]) { s->done = -1; return; }
    s->raw_at = hc_pos + 1;
    s->linked = !(flg & 0x20);
    stream_next_block(s, kk, use_nt);
}

static inline size_t safe_iters(const Stream *s) {
    if (s->done || s->ip >= s->ifast || s->op >= s->ofast) return 0;
    size_t ni = (size_t)(s->ifast - s->ip) / 10;
    size_t no = (size_t)(s->ofast - s->op) / 24;
    return ni < no ? ni : no;
}

static __attribute__((noinline)) void stream_step_slow(Stream *s, uint32_t kk, int use_nt) {
    int r = decode_one_slow(&s->ip, s->iend, &s->op, s->oend, s->low, &s->zeros);
    if (r < 0) { s->done = -1; return; }
    if (r == 0) stream_next_block(s, kk, use_nt);
    else if (!s->p64k && (size_t)(s->op - s->low) >= 65536) s->p64k = 1;
}

static inline void stream_finish(Stream *s, pkt_meta_t *meta, uint32_t kk, int use_nt) {
    pkt_meta_t *m = &meta[s->pkt_idx];
    m->zero_offs = s->zeros;
    m->flags = s->flags;
    if (s->done == 1) {
        stream_flush(s, kk, 1, use_nt);
        if (s->done == 1 && s->hdr_ok && s->direct_ok && s->ev_emitted == s->ev_total) {
            m->actual_n = s->ev_total;
            m->first_t = s->first_t;
            m->last_t = s->last_t;
            m->flags = s->flags;
            m->status = s->flags ? 1 : 0;
            return;
        }
    }
    m->status = 2;
}

#define STEP_P64(IP, OP, EXIT) do { \
    uint64_t t = *(IP); \
    if (__builtin_expect((((t & 0x8F) + 3) & 0x90) != 0, 0)) goto EXIT; \
    uint64_t l = t >> 4, m = t & 15; \
    const uint8_t *nip = (IP) + 1 + l; \
    uint64_t off = rd16(nip); \
    if (__builtin_expect(off < 16, 0)) goto EXIT; \
    uint64_t tot = l + m + 4; \
    if (__builtin_expect(tot <= 16, 1)) { \
        st128((OP), _mm_mask_mov_epi8(ld128((OP) - off), KM16[l], ld128((IP) + 1))); \
    } else { \
        wr64((OP), rd64((IP) + 1)); \
        uint8_t *p = (OP) + l; \
        st128(p, ld128(p - off)); \
    } \
    (OP) += tot; (IP) = nip + 2; \
} while (0)

#define STEP_CHK(IP, OP, LO, EXIT) do { \
    uint64_t t = *(IP); \
    if (__builtin_expect((((t & 0x8F) + 3) & 0x90) != 0, 0)) goto EXIT; \
    uint64_t l = t >> 4, m = t & 15; \
    const uint8_t *nip = (IP) + 1 + l; \
    uint64_t off = rd16(nip); \
    uint8_t *p = (OP) + l; \
    if (__builtin_expect(off < 16 || (p - off) < (LO), 0)) goto EXIT; \
    uint64_t tot = l + m + 4; \
    if (__builtin_expect(tot <= 16 && ((OP) - off) >= (LO), 1)) { \
        st128((OP), _mm_mask_mov_epi8(ld128((OP) - off), KM16[l], ld128((IP) + 1))); \
    } else { \
        wr64((OP), rd64((IP) + 1)); \
        st128(p, ld128(p - off)); \
    } \
    (OP) += tot; (IP) = nip + 2; \
} while (0)
static __attribute__((noinline)) void drain_one(Stream *s, uint32_t kk, int use_nt) {
    size_t c = safe_iters(s);
    if (c > 0) {
        const uint8_t *ip = s->ip; uint8_t *op = s->op; const uint8_t *lo = s->low;
        if (s->p64k) {
            while (c--) { STEP_P64(ip, op, d1p); }
        d1p: ;
        } else {
            while (c--) { STEP_CHK(ip, op, lo, d1c); }
        d1c: ;
        }
        s->ip = ip; s->op = op;
        if (!s->p64k && (size_t)(op - lo) >= 65536) s->p64k = 1;
    }
    if (s->done == 0) stream_step_slow(s, kk, use_nt);
}
#define MAX_WORKERS 64
#define MAX_SLOTS_PER_W 4
#define SCRATCH_CAP (1U << 20)
#define SCRATCH_STRIDE (SCRATCH_CAP + 1088U)
#define INBUF_CAP (512U << 10)
typedef struct {
    const uint8_t *mmap_base;
    uint64_t       fsize;
    int            fd;
    const pk_t    *pk;
    const size_t  *pre;
    size_t         np;
    cd_t          *dst;
    pkt_meta_t    *meta;
    uint32_t       kk;
    int            k_ways;
    int            use_nt;
    int            atomic_claim;
    __attribute__((aligned(64))) size_t next_p;
} job_t;

typedef struct {
    int            nthreads;
    int            nworkers_alive;
    pthread_t      tids[MAX_WORKERS];
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    __attribute__((aligned(64))) uint64_t gen;
    __attribute__((aligned(64))) int done_count;
    __attribute__((aligned(64))) int n_sleeping;
    int            shutdown;
    int            active_workers;
    job_t         *cur_job;
    uint8_t       *all_sc;
    uint8_t       *all_in;
    int            buf_cap_threads;
    cpu_set_t      last_aff_mask;
    int            has_aff_mask;
    int            pinned_nthreads;
    int            worker_cpu[MAX_WORKERS];
} pool_t;

static pool_t g_pool = {
    .nthreads = 1,
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_start = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

static inline size_t claim_pkt(job_t *j) {
    if (j->atomic_claim) return __atomic_fetch_add(&j->next_p, 1, __ATOMIC_RELAXED);
    return j->next_p++;
}
static inline const uint8_t *load_pkt(const job_t *j, const pk_t *pk, uint8_t *inbuf) {
    if (pk->off > j->fsize || pk->size > j->fsize - pk->off) return NULL;
    if (j->mmap_base) return j->mmap_base + pk->off;
    if (pk->size > INBUF_CAP) return NULL;
    if (pread_full(j->fd, inbuf, pk->size, pk->off) != 0) return NULL;
    return inbuf;
}

static __attribute__((noinline)) void run_worker_lz4_k2(job_t *j, uint8_t *sc[4], uint8_t *inb[4]) {
    Stream st[2]; int alive = 0;
    uint32_t kk = j->kk; int use_nt = j->use_nt;
    for (int i = 0; i < 2; i++) {
        size_t p = claim_pkt(j);
        if (p < j->np) {
            const uint8_t *raw = load_pkt(j, &j->pk[p], inb[i]);
            stream_init(&st[i], p, raw, j->pk[p].size, j->pk[p].elements, sc[i], SCRATCH_CAP,
                        j->dst ? j->dst + j->pre[p] : NULL, kk, use_nt);
            alive++;
        } else st[i].done = 2;
    }
    while (alive) {
        if (alive == 2) {
            size_t c0 = safe_iters(&st[0]), c1 = safe_iters(&st[1]);
            size_t cnt = c0 < c1 ? c0 : c1;
            if (cnt > 0 && st[0].p64k && st[1].p64k) {
                const uint8_t *ip0 = st[0].ip, *ip1 = st[1].ip;
                uint8_t *op0 = st[0].op, *op1 = st[1].op;
                while (cnt--) { STEP_P64(ip0, op0, k2_ex0); STEP_P64(ip1, op1, k2_ex1); }
                goto k2_dp;
            k2_ex0: st[0].ip = ip0; st[0].op = op0; st[1].ip = ip1; st[1].op = op1; stream_step_slow(&st[0], kk, use_nt); goto k2_ap;
            k2_ex1: st[0].ip = ip0; st[0].op = op0; st[1].ip = ip1; st[1].op = op1; stream_step_slow(&st[1], kk, use_nt); goto k2_ap;
            k2_dp:  st[0].ip = ip0; st[0].op = op0; st[1].ip = ip1; st[1].op = op1;
            k2_ap: ;
            } else if (cnt > 0) {
                const uint8_t *ip0 = st[0].ip, *ip1 = st[1].ip;
                uint8_t *op0 = st[0].op, *op1 = st[1].op;
                const uint8_t *lo0 = st[0].low, *lo1 = st[1].low;
                while (cnt--) { STEP_CHK(ip0, op0, lo0, k2_cx0); STEP_CHK(ip1, op1, lo1, k2_cx1); }
                goto k2_dc;
            k2_cx0: st[0].ip = ip0; st[0].op = op0; st[1].ip = ip1; st[1].op = op1; stream_step_slow(&st[0], kk, use_nt); goto k2_ac;
            k2_cx1: st[0].ip = ip0; st[0].op = op0; st[1].ip = ip1; st[1].op = op1; stream_step_slow(&st[1], kk, use_nt); goto k2_ac;
            k2_dc:  st[0].ip = ip0; st[0].op = op0; st[1].ip = ip1; st[1].op = op1;
            k2_ac: ;
            }
        }
        for (int i = 0; i < 2; i++) {
            if (st[i].done == 0) {
                if (!st[i].p64k && (size_t)(st[i].op - st[i].low) >= 65536) st[i].p64k = 1;
                if (alive < 2) drain_one(&st[i], kk, use_nt);
                else if (safe_iters(&st[i]) == 0) stream_step_slow(&st[i], kk, use_nt);
            }
            if (st[i].done == 1 || st[i].done == -1) {
                stream_finish(&st[i], j->meta, kk, use_nt);
                size_t p = claim_pkt(j);
                if (p < j->np) {
                    const uint8_t *raw = load_pkt(j, &j->pk[p], inb[i]);
                    stream_init(&st[i], p, raw, j->pk[p].size, j->pk[p].elements, sc[i], SCRATCH_CAP,
                                j->dst ? j->dst + j->pre[p] : NULL, kk, use_nt);
                } else { st[i].done = 2; alive--; }
            }
        }
    }
    if (use_nt) _mm_sfence();
}

static __attribute__((noinline)) void run_worker_lz4_k3(job_t *j, uint8_t *sc[4], uint8_t *inb[4]) {
    Stream st[3]; int alive = 0;
    uint32_t kk = j->kk; int use_nt = j->use_nt;
    for (int i = 0; i < 3; i++) {
        size_t p = claim_pkt(j);
        if (p < j->np) {
            const uint8_t *raw = load_pkt(j, &j->pk[p], inb[i]);
            stream_init(&st[i], p, raw, j->pk[p].size, j->pk[p].elements, sc[i], SCRATCH_CAP,
                        j->dst ? j->dst + j->pre[p] : NULL, kk, use_nt);
            alive++;
        } else st[i].done = 2;
    }
    while (alive) {
        if (alive == 3) {
            size_t c0 = safe_iters(&st[0]), c1 = safe_iters(&st[1]), c2 = safe_iters(&st[2]);
            size_t cnt = c0 < c1 ? c0 : c1; if (c2 < cnt) cnt = c2;
            if (cnt > 0 && st[0].p64k && st[1].p64k && st[2].p64k) {
                const uint8_t *ip0 = st[0].ip, *ip1 = st[1].ip, *ip2 = st[2].ip;
                uint8_t *op0 = st[0].op, *op1 = st[1].op, *op2 = st[2].op;
                while (cnt--) { STEP_P64(ip0, op0, k3_ex0); STEP_P64(ip1, op1, k3_ex1); STEP_P64(ip2, op2, k3_ex2); }
                goto k3_dp;
            k3_ex0: st[0].ip=ip0;st[0].op=op0;st[1].ip=ip1;st[1].op=op1;st[2].ip=ip2;st[2].op=op2; stream_step_slow(&st[0],kk,use_nt); goto k3_ap;
            k3_ex1: st[0].ip=ip0;st[0].op=op0;st[1].ip=ip1;st[1].op=op1;st[2].ip=ip2;st[2].op=op2; stream_step_slow(&st[1],kk,use_nt); goto k3_ap;
            k3_ex2: st[0].ip=ip0;st[0].op=op0;st[1].ip=ip1;st[1].op=op1;st[2].ip=ip2;st[2].op=op2; stream_step_slow(&st[2],kk,use_nt); goto k3_ap;
            k3_dp:  st[0].ip=ip0;st[0].op=op0;st[1].ip=ip1;st[1].op=op1;st[2].ip=ip2;st[2].op=op2;
            k3_ap: ;
            } else if (cnt > 0) {
                const uint8_t *ip0 = st[0].ip, *ip1 = st[1].ip, *ip2 = st[2].ip;
                uint8_t *op0 = st[0].op, *op1 = st[1].op, *op2 = st[2].op;
                const uint8_t *lo0 = st[0].low, *lo1 = st[1].low, *lo2 = st[2].low;
                while (cnt--) { STEP_CHK(ip0, op0, lo0, k3_cx0); STEP_CHK(ip1, op1, lo1, k3_cx1); STEP_CHK(ip2, op2, lo2, k3_cx2); }
                goto k3_dc;
            k3_cx0: st[0].ip=ip0;st[0].op=op0;st[1].ip=ip1;st[1].op=op1;st[2].ip=ip2;st[2].op=op2; stream_step_slow(&st[0],kk,use_nt); goto k3_ac;
            k3_cx1: st[0].ip=ip0;st[0].op=op0;st[1].ip=ip1;st[1].op=op1;st[2].ip=ip2;st[2].op=op2; stream_step_slow(&st[1],kk,use_nt); goto k3_ac;
            k3_cx2: st[0].ip=ip0;st[0].op=op0;st[1].ip=ip1;st[1].op=op1;st[2].ip=ip2;st[2].op=op2; stream_step_slow(&st[2],kk,use_nt); goto k3_ac;
            k3_dc:  st[0].ip=ip0;st[0].op=op0;st[1].ip=ip1;st[1].op=op1;st[2].ip=ip2;st[2].op=op2;
            k3_ac: ;
            }
        }
        for (int i = 0; i < 3; i++) {
            if (st[i].done == 0) {
                if (!st[i].p64k && (size_t)(st[i].op - st[i].low) >= 65536) st[i].p64k = 1;
                if (alive < 3) drain_one(&st[i], kk, use_nt);
                else if (safe_iters(&st[i]) == 0) stream_step_slow(&st[i], kk, use_nt);
            }
            if (st[i].done == 1 || st[i].done == -1) {
                stream_finish(&st[i], j->meta, kk, use_nt);
                size_t p = claim_pkt(j);
                if (p < j->np) {
                    const uint8_t *raw = load_pkt(j, &j->pk[p], inb[i]);
                    stream_init(&st[i], p, raw, j->pk[p].size, j->pk[p].elements, sc[i], SCRATCH_CAP,
                                j->dst ? j->dst + j->pre[p] : NULL, kk, use_nt);
                } else { st[i].done = 2; alive--; }
            }
        }
    }
    if (use_nt) _mm_sfence();
}
static void worker_execute(int tid, job_t *j) {
    uint8_t *sc[4], *inb[4];
    for (int i = 0; i < 4; i++) {
        sc[i]  = g_pool.all_sc + ((size_t)tid * MAX_SLOTS_PER_W + (size_t)i) * SCRATCH_STRIDE;
        inb[i] = g_pool.all_in + ((size_t)tid * MAX_SLOTS_PER_W + (size_t)i) * INBUF_CAP;
    }
    if (j->k_ways == 3) run_worker_lz4_k3(j, sc, inb);
    else                run_worker_lz4_k2(j, sc, inb);
}

static void *pool_worker_main(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t my_gen = 0;
    for (;;) {
        uint64_t g = __atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE);
        if (g == my_gen) {
            for (int sp = 0; sp < 40000; sp++) {
                _mm_pause();
                g = __atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE);
                if (g != my_gen || __atomic_load_n(&g_pool.shutdown, __ATOMIC_RELAXED)) break;
            }
        }
        if (g == my_gen) {
            pthread_mutex_lock(&g_pool.mu);
            __atomic_add_fetch(&g_pool.n_sleeping, 1, __ATOMIC_SEQ_CST);
            while (__atomic_load_n(&g_pool.gen, __ATOMIC_SEQ_CST) == my_gen && !g_pool.shutdown) {
                pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
            }
            __atomic_sub_fetch(&g_pool.n_sleeping, 1, __ATOMIC_RELEASE);
            g = __atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE);
            int sd = g_pool.shutdown;
            pthread_mutex_unlock(&g_pool.mu);
            if (sd) return NULL;
        }
        if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_RELAXED)) return NULL;
        my_gen = g;
        int active = __atomic_load_n(&g_pool.active_workers, __ATOMIC_ACQUIRE);
        if (tid < active) {
            worker_execute(tid, g_pool.cur_job);
            int d = __atomic_add_fetch(&g_pool.done_count, 1, __ATOMIC_ACQ_REL);
            if (d == active - 1) {
                pthread_mutex_lock(&g_pool.mu);
                pthread_cond_signal(&g_pool.cv_done);
                pthread_mutex_unlock(&g_pool.mu);
            }
        }
    }
}

static int pool_sync_affinity(int nthreads, cpu_set_t *out_orig_mask, int *out_pinned_main) {
    *out_pinned_main = 0;
    if (nthreads <= 1) return 0;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return 0;
    *out_orig_mask = mask;

    int avail[MAX_WORKERS * 2];
    int n_avail = 0;
    for (int c = 0; c < CPU_SETSIZE && n_avail < MAX_WORKERS * 2; c++) {
        if (CPU_ISSET(c, &mask)) avail[n_avail++] = c;
    }
    if (n_avail < nthreads) return 0;

    if (!g_pool.has_aff_mask || g_pool.pinned_nthreads != nthreads ||
        memcmp(&mask, &g_pool.last_aff_mask, sizeof(mask)) != 0) {
        for (int tid = 1; tid < nthreads; tid++) {
            cpu_set_t wset;
            CPU_ZERO(&wset);
            CPU_SET(avail[tid], &wset);
            pthread_setaffinity_np(g_pool.tids[tid], sizeof(wset), &wset);
            g_pool.worker_cpu[tid] = avail[tid];
        }
        g_pool.worker_cpu[0] = avail[0];
        g_pool.last_aff_mask = mask;
        g_pool.has_aff_mask = 1;
        g_pool.pinned_nthreads = nthreads;
    }

    cpu_set_t mset;
    CPU_ZERO(&mset);
    CPU_SET(g_pool.worker_cpu[0], &mset);
    if (pthread_setaffinity_np(pthread_self(), sizeof(mset), &mset) == 0) {
        *out_pinned_main = 1;
    }
    return 1;
}

static int pool_ensure(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_WORKERS) nthreads = MAX_WORKERS;
    if (nthreads > g_pool.buf_cap_threads) {
        int new_cap = nthreads;
        size_t sc_bytes = ((size_t)new_cap * MAX_SLOTS_PER_W * SCRATCH_STRIDE + (2U << 20) - 1) & ~((size_t)(2U << 20) - 1);
        size_t in_bytes = ((size_t)new_cap * MAX_SLOTS_PER_W * INBUF_CAP + (2U << 20) - 1) & ~((size_t)(2U << 20) - 1);
        uint8_t *nsc = NULL, *nin = NULL;
        if (posix_memalign((void **)&nsc, 2U << 20, sc_bytes) != 0) return -1;
        if (posix_memalign((void **)&nin, 2U << 20, in_bytes) != 0) { free(nsc); return -1; }
#ifdef MADV_HUGEPAGE
        madvise(nsc, sc_bytes, MADV_HUGEPAGE);
        madvise(nin, in_bytes, MADV_HUGEPAGE);
#endif
        memset(nsc, 0, sc_bytes);
        memset(nin, 0, in_bytes);
        free(g_pool.all_sc);
        free(g_pool.all_in);
        g_pool.all_sc = nsc;
        g_pool.all_in = nin;
        g_pool.buf_cap_threads = new_cap;
    }
    while (g_pool.nworkers_alive < nthreads - 1) {
        int tid = g_pool.nworkers_alive + 1;
        if (pthread_create(&g_pool.tids[tid], NULL, pool_worker_main, (void *)(intptr_t)tid) != 0) return -1;
        g_pool.nworkers_alive++;
    }
    g_pool.nthreads = nthreads;
    return 0;
}

static void pool_run(job_t *j, int nthreads) {
    if (nthreads <= 1) {
        j->atomic_claim = 0;
        worker_execute(0, j);
        return;
    }
    cpu_set_t orig_mask;
    int pinned_main = 0;
    pool_sync_affinity(nthreads, &orig_mask, &pinned_main);

    j->atomic_claim = 1;
    g_pool.cur_job = j;
    __atomic_store_n(&g_pool.done_count, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_pool.active_workers, nthreads, __ATOMIC_RELEASE);
    __atomic_add_fetch(&g_pool.gen, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_pool.n_sleeping, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&g_pool.mu);
        pthread_cond_broadcast(&g_pool.cv_start);
        pthread_mutex_unlock(&g_pool.mu);
    }

    worker_execute(0, j);

    int target = nthreads - 1;
    for (int sp = 0; sp < 200000; sp++) {
        if (__atomic_load_n(&g_pool.done_count, __ATOMIC_ACQUIRE) == target) goto done_wait;
        _mm_pause();
    }
    pthread_mutex_lock(&g_pool.mu);
    while (__atomic_load_n(&g_pool.done_count, __ATOMIC_ACQUIRE) < target) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
done_wait:
    if (pinned_main) {
        pthread_setaffinity_np(pthread_self(), sizeof(orig_mask), &orig_mask);
    }
}
static pthread_mutex_t g_run_mu = PTHREAD_MUTEX_INITIALIZER;

int event_vision_sdk_a4_run(int fd, uint64_t fsize, const pk_t *pk, const size_t *pre, size_t np, cd_t *dst,
                            pkt_meta_t *meta, uint32_t kk, int comp, int nthreads)
{
    if (np == 0) return 0;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_WORKERS) nthreads = MAX_WORKERS;
    for (size_t p = 0; p < np; p++) meta[p].status = 2;
    pthread_mutex_lock(&g_run_mu);
    if (pool_ensure(nthreads) != 0) { pthread_mutex_unlock(&g_run_mu); return -1; }
    const uint8_t *map = NULL;
    if (nthreads == 1 && fsize > 0) {
        void *m = mmap(NULL, (size_t)fsize, PROT_READ, MAP_SHARED, fd, 0);
        if (m != MAP_FAILED) {
            map = (const uint8_t *)m;
            uint64_t ev = 0;
            for (size_t p = 0; p < np; p++) ev += pk[p].size;
            if (fsize >= (1U << 20) && ev * 4ULL < fsize * 3ULL) madvise(m, (size_t)fsize, MADV_RANDOM);
        }
    }
    size_t total = pre[np];
    job_t j = {
        .mmap_base = map, .fsize = fsize, .fd = fd, .pk = pk, .pre = pre, .np = np, .dst = dst, .meta = meta,
        .kk = kk, .k_ways = (nthreads <= 1 && comp == 1) ? 3 : 2, .use_nt = total >= 65536, .next_p = 0, .atomic_claim = 0,
    };
    pool_run(&j, nthreads);
    if (map) munmap((void *)map, (size_t)fsize);
    pthread_mutex_unlock(&g_run_mu);
    return 0;
}
