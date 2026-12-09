#include "opc_chain_rt.hpp"
#include <fcntl.h>
#include <mutex>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void *xalloc(size_t bytes, size_t align) {
    if (align < sizeof(void *)) align = sizeof(void *);
    if (bytes == 0) bytes = align;
    size_t rounded = (bytes + align - 1) & ~(align - 1);
    void *p = nullptr;
    if (posix_memalign(&p, align, rounded) != 0 || !p) {
        fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", bytes);
        exit(2);
    }
    return p;
}

static void pretouch(void *p, size_t bytes) {
    volatile u8 *b = (volatile u8 *)p;
    for (size_t i = 0; i < bytes; i += 4096) b[i] = 0;
}

struct ChPool {
    pthread_t threads[CH_MAX_THREADS];
    pthread_mutex_t mtx;
    pthread_cond_t cv;
    alignas(64) std::atomic<u64> w_epoch[CH_MAX_THREADS];
    alignas(64) std::atomic<int> done_cnt{0};
    alignas(64) std::atomic<int> sleeping{0};
    u64 cur_epoch = 0;
    ChPoolFn fn = nullptr;
    void *arg = nullptr;
    int nt = 1;
    int max_workers = 0;
    int shutdown = 0;
    bool inited = false;
    int cpus[CH_MAX_THREADS];
    int n_cpus = 0;
};

static ChPool g_pool;

static void pin_current_thread(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void *ch_pool_worker(void *param) {
    int tid = (int)(intptr_t)param;
    if (g_pool.n_cpus >= 2) pin_current_thread(g_pool.cpus[tid % g_pool.n_cpus]);
    u64 seen = 0;
    for (;;) {
        u64 ep = g_pool.w_epoch[tid].load(std::memory_order_acquire);
        if (ep == seen) {
            for (int sp = 0; sp < 4000; ++sp) {
                _mm_pause();
                ep = g_pool.w_epoch[tid].load(std::memory_order_acquire);
                if (ep != seen) break;
            }
        }
        if (ep == seen) {
            pthread_mutex_lock(&g_pool.mtx);
            g_pool.sleeping.fetch_add(1, std::memory_order_seq_cst);
            while (!g_pool.shutdown && g_pool.w_epoch[tid].load(std::memory_order_seq_cst) == seen)
                pthread_cond_wait(&g_pool.cv, &g_pool.mtx);
            g_pool.sleeping.fetch_sub(1, std::memory_order_relaxed);
            ep = g_pool.w_epoch[tid].load(std::memory_order_acquire);
            int sd = g_pool.shutdown;
            pthread_mutex_unlock(&g_pool.mtx);
            if (sd) return nullptr;
        }
        seen = ep;
        int nt = g_pool.nt;
        ChPoolFn fn = g_pool.fn;
        void *arg = g_pool.arg;
        fn(tid, nt, arg);
        g_pool.done_cnt.fetch_add(1, std::memory_order_release);
    }
}

extern "C" void ch_core_init(int max_threads) {
    if (g_pool.inited) return;
    if (max_threads < 1) max_threads = 1;
    if (max_threads > CH_MAX_THREADS) max_threads = CH_MAX_THREADS;
    g_pool.max_workers = max_threads;
    for (int t = 0; t < CH_MAX_THREADS; ++t) g_pool.w_epoch[t].store(0, std::memory_order_relaxed);
    cpu_set_t mask;
    CPU_ZERO(&mask);
    g_pool.n_cpus = 0;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE && g_pool.n_cpus < CH_MAX_THREADS; ++c) {
            if (CPU_ISSET(c, &mask)) g_pool.cpus[g_pool.n_cpus++] = c;
        }
    }
    if (g_pool.n_cpus >= 2) pin_current_thread(g_pool.cpus[0]);
    pthread_mutex_init(&g_pool.mtx, nullptr);
    pthread_cond_init(&g_pool.cv, nullptr);
    for (int t = 1; t < max_threads; ++t) {
        if (pthread_create(&g_pool.threads[t], nullptr, ch_pool_worker, (void *)(intptr_t)t) != 0) {
            fprintf(stderr, "FATAL: pthread_create failed\n"); exit(2);
        }
    }
    g_pool.inited = true;
}

extern "C" void ch_pool_run(int nt, ChPoolFn fn, void *arg) {
    if (nt <= 1) { fn(0, 1, arg); return; }
    if (!g_pool.inited) ch_core_init(CH_MAX_THREADS);
    if (nt > g_pool.max_workers) nt = g_pool.max_workers;
    g_pool.fn = fn;
    g_pool.arg = arg;
    g_pool.nt = nt;
    g_pool.done_cnt.store(0, std::memory_order_relaxed);
    u64 ep = ++g_pool.cur_epoch;
    for (int t = 1; t < nt; ++t) g_pool.w_epoch[t].store(ep, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (__builtin_expect(g_pool.sleeping.load(std::memory_order_seq_cst) > 0, 0)) {
        pthread_mutex_lock(&g_pool.mtx);
        pthread_cond_broadcast(&g_pool.cv);
        pthread_mutex_unlock(&g_pool.mtx);
    }
    fn(0, nt, arg);
    int target = nt - 1;
    while (g_pool.done_cnt.load(std::memory_order_acquire) < target) _mm_pause();
}

struct ChSlab {
    void *ptr;
    size_t cap;
    bool in_use;
};

static std::mutex g_slab_mtx;
static std::vector<ChSlab *> g_slabs;
static int g_fresh_alloc = 0;

extern "C" void ch_slab_set_fresh(int fresh) { g_fresh_alloc = fresh; }

extern "C" void *ch_fresh_alloc(size_t bytes) {
    return xalloc(bytes, 64);
}

extern "C" void ch_fresh_free(void *ptr) {
    free(ptr);
}

extern "C" void *ch_slab_acquire(size_t bytes, void **handle_out) {
    size_t need = (bytes + 4095) & ~(size_t)4095;
    if (need < 4096) need = 4096;
    if (g_fresh_alloc) {
        ChSlab *e = new ChSlab{xalloc(need, 64), need, true};
        *handle_out = e;
        return e->ptr;
    }
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    ChSlab *best = nullptr;
    for (ChSlab *e : g_slabs) {
        if (!e->in_use && e->cap >= need && e->cap <= need * 2 + (8ULL << 20)) {
            if (!best || e->cap < best->cap) best = e;
        }
    }
    if (best) {
        best->in_use = true;
        *handle_out = best;
        return best->ptr;
    }
    void *p = xalloc(need, 64);
    pretouch(p, need);
    ChSlab *e = new ChSlab{p, need, true};
    g_slabs.push_back(e);
    *handle_out = e;
    return p;
}

extern "C" void ch_slab_release(void *handle) {
    if (!handle) return;
    ChSlab *e = (ChSlab *)handle;
    if (g_fresh_alloc) {
        free(e->ptr);
        delete e;
        return;
    }
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    e->in_use = false;
}

static ChWorkerState g_ws[CH_MAX_THREADS] = {};
static ChThreadFifo g_fifos[CH_MAX_THREADS] = {};
static u16 *g_stream_reuse_buf = nullptr;

extern "C" ChWorkerState *ch_worker_state_get(int tid) {
    return &g_ws[tid & 15];
}

extern "C" void ch_worker_ensure_denoise(ChWorkerState *st, size_t n) {
    if (n + 64 > st->denoise_cap) {
        free(st->denoise_ts);
        st->denoise_cap = n + 256;
        st->denoise_ts = (u32 *)xalloc(st->denoise_cap * sizeof(u32), 64);
        memset(st->denoise_ts, 0, st->denoise_cap * sizeof(u32));
        st->denoise_epoch = 0;
    }
}

extern "C" void ch_worker_ensure_denoise_u16(ChWorkerState *st, size_t n) {
    if (n + 64 > st->denoise_u16_cap) {
        free(st->denoise_u16);
        st->denoise_u16_cap = n + 256;
        st->denoise_u16 = (u16 *)xalloc(st->denoise_u16_cap * sizeof(u16), 64);
        memset(st->denoise_u16, 0, st->denoise_u16_cap * sizeof(u16));
    }
}

extern "C" void ch_worker_ensure_ddirty(ChWorkerState *st, size_t n) {
    if (n + 64 > st->d_dirty_cap) {
        free(st->d_dirty);
        st->d_dirty_cap = n + 256;
        st->d_dirty = (u32 *)xalloc(st->d_dirty_cap * sizeof(u32), 64);
    }
}

extern "C" void ch_worker_ensure_surf(ChWorkerState *st, size_t n) {
    if (n + 64 > st->surf_cap) {
        free(st->surf_ts);
        st->surf_cap = n + 256;
        st->surf_ts = (u32 *)xalloc(st->surf_cap * sizeof(u32), 64);
        memset(st->surf_ts, 0, st->surf_cap * sizeof(u32));
        st->surf_epoch = 0;
    }
}

extern "C" void ch_worker_ensure_surf_u16(ChWorkerState *st, size_t n) {
    if (n + 64 > st->surf_u16_cap) {
        free(st->surf_u16);
        st->surf_u16_cap = n + 256;
        st->surf_u16 = (u16 *)xalloc(st->surf_u16_cap * sizeof(u16), 64);
        memset(st->surf_u16, 0, st->surf_u16_cap * sizeof(u16));
    }
}

extern "C" void ch_worker_ensure_seen(ChWorkerState *st, size_t nwords) {
    if (nwords + 16 > st->seen_cap) {
        free(st->seen_bits);
        st->seen_cap = nwords + 64;
        st->seen_bits = (u32 *)xalloc(st->seen_cap * sizeof(u32), 64);
        memset(st->seen_bits, 0, st->seen_cap * sizeof(u32));
    }
}

extern "C" void ch_worker_ensure_rev_tok(ChWorkerState *st, size_t n) {
    if (n + 64 > st->rev_tok_cap) {
        free(st->rev_tok);
        st->rev_tok_cap = n + 256;
        st->rev_tok = (ChRevTok *)xalloc(st->rev_tok_cap * sizeof(ChRevTok), 64);
    }
}

extern "C" void ch_worker_ensure_blk(ChWorkerState *st, size_t nwords) {
    if (nwords + 16 > st->blk_cap) {
        free(st->blk_dirty);
        free(st->prev_blk_dirty);
        st->blk_cap = nwords + 64;
        st->blk_dirty = (u64 *)xalloc(st->blk_cap * sizeof(u64), 64);
        st->prev_blk_dirty = (u64 *)xalloc(st->blk_cap * sizeof(u64), 64);
        memset(st->blk_dirty, 0, st->blk_cap * sizeof(u64));
        memset(st->prev_blk_dirty, 0, st->blk_cap * sizeof(u64));
        st->prev_blk_words = 0;
        st->prev_blk_mode = 0;
    }
}

extern "C" void ch_worker_ensure_dmask(ChWorkerState *st, size_t n) {
    if (n + 64 > st->dirty_mask_cap) {
        free(st->dirty_mask);
        st->dirty_mask_cap = n + 256;
        st->dirty_mask = (u8 *)xalloc(st->dirty_mask_cap, 64);
        memset(st->dirty_mask, 0, st->dirty_mask_cap);
    }
}

extern "C" void ch_worker_ensure_band(ChWorkerState *st, size_t n) {
    if (n + 64 > st->band_cap) {
        free(st->band_buf);
        st->band_cap = n + 256;
        st->band_buf = (float *)xalloc(st->band_cap * sizeof(float), 64);
    }
}

extern "C" void ch_worker_ensure_dirty(ChWorkerState *st, size_t n) {
    if (n + 64 > st->dirty_cap) {
        free(st->dirty);
        st->dirty_cap = n + 256;
        st->dirty = (u32 *)xalloc(st->dirty_cap * sizeof(u32), 64);
    }
}

extern "C" void ch_worker_ensure_ev(ChWorkerState *st, size_t n) {
    if (n + 64 > st->ev_cap) {
        size_t nc = st->ev_cap ? st->ev_cap : (1u << 18);
        while (nc < n + 64) nc <<= 1;
        st->ev_pix = (u32 *)realloc(st->ev_pix, nc * sizeof(u32));
        st->ev_trel = (u32 *)realloc(st->ev_trel, nc * sizeof(u32));
        st->ev_cap = nc;
    }
}

extern "C" void ch_worker_ensure_out(ChWorkerState *st, size_t n, int sink_id) {
    if (n > st->out_cap) {
        free(st->out_buf);
        st->out_cap = n + 64;
        st->out_buf = (float *)xalloc(st->out_cap * sizeof(float), 64);
        memset(st->out_buf, 0, st->out_cap * sizeof(float));
        st->prev_ndirty = 0;
        st->prev_vox_used_ev = 0;
        st->prev_blk_mode = 0;
        st->prev_blk_words = 0;
        if (st->prev_blk_dirty) memset(st->prev_blk_dirty, 0, st->blk_cap * sizeof(u64));
        st->last_out_elems = n;
        st->last_sink = sink_id;
    } else if (st->last_out_elems != n || st->last_sink != sink_id) {
        memset(st->out_buf, 0, n * sizeof(float));
        if (st->dirty_mask) memset(st->dirty_mask, 0, st->dirty_mask_cap);
        if (st->prev_blk_dirty) memset(st->prev_blk_dirty, 0, st->blk_cap * sizeof(u64));
        st->prev_ndirty = 0;
        st->prev_vox_used_ev = 0;
        st->prev_blk_mode = 0;
        st->prev_blk_words = 0;
        st->last_out_elems = n;
        st->last_sink = sink_id;
    }
}

extern "C" ChThreadFifo *ch_fifo_get(int tid, int nbands, size_t est_events) {
    ChThreadFifo *f = &g_fifos[tid & 15];
    u32 need = (u32)(nbands + 512 + (est_events * 3) / (CH_FIFO_PAGE_WORDS - 32) + 1024);
    if (f->cap_pages < need) {
        free(f->pages);
        f->cap_pages = need;
        f->pages = (ChFifoPage *)xalloc((size_t)need * sizeof(ChFifoPage), CH_FIFO_PAGE_BYTES);
    }
    return f;
}

static size_t parse_hdr_mem(const u8 *p, size_t fsz) {
    size_t lim = fsz < 65536 ? fsz : 65536;
    size_t off = 0;
    while (off < lim && p[off] == '%') {
        const u8 *nl = (const u8 *)memchr(p + off, '\n', lim - off);
        if (!nl) break;
        int is_end = (size_t)(nl - (p + off)) >= 5 && memcmp(p + off, "% end", 5) == 0;
        off = (size_t)(nl - p) + 1;
        if (is_end) break;
    }
    return off;
}

static size_t parse_hdr_fd(int fd, size_t fsz) {
    u8 hbuf[65536];
    ssize_t r = pread(fd, hbuf, sizeof(hbuf), 0);
    if (r <= 0) return 0;
    size_t lim = (size_t)r;
    if (lim > fsz) lim = fsz;
    return parse_hdr_mem(hbuf, lim);
}

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

extern "C" void ch_madvise_populate(const void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    uintptr_t p0 = (uintptr_t)ptr & ~(uintptr_t)4095;
    size_t plen = (size_t)(((uintptr_t)ptr + len) - p0);
    madvise((void *)p0, plen, MADV_POPULATE_READ);
}

extern "C" int ch_raw_map(const char *path, int populate, RawBufC *out) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return -1; }
    size_t fsz = (size_t)st.st_size;
    int flags = MAP_PRIVATE | (populate ? MAP_POPULATE : 0);
    void *mp = mmap(nullptr, fsz, PROT_READ, flags, fd, 0);
    close(fd);
    if (mp == MAP_FAILED) return -1;
    const u8 *p = (const u8 *)mp;
    size_t hdr = parse_hdr_mem(p, fsz);
    size_t payload = (fsz > hdr) ? (fsz - hdr) : 0;
    out->buf = (u8 *)(p + hdr);
    out->buf_cap = payload;
    out->file_size = fsz;
    out->hdr_off = hdr;
    out->w = (const u16 *)(p + hdr);
    out->n = (i64)(payload / 2);
    out->owned = 0;
    out->is_mmap = 1;
    out->map_base = mp;
    out->map_len = fsz;
    return 0;
}

extern "C" int ch_raw_read_all(const char *path, int nt, int reuse, RawBufC *out) {
    (void)nt;
    (void)reuse;
    return ch_raw_map(path, 1, out);
}

extern "C" void ch_raw_buf_release(RawBufC *m) {
    if (m->is_mmap && m->map_base && m->map_len) munmap(m->map_base, m->map_len);
    else if (m->owned && m->buf) free(m->buf);
    memset(m, 0, sizeof(*m));
}

extern "C" int ch_stream_open(const char *path, int reuse, RawStreamC *out) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return -1; }
    size_t fsz = (size_t)st.st_size;
    size_t hdr = parse_hdr_fd(fd, fsz);
    posix_fadvise(fd, (off_t)hdr, 0, POSIX_FADV_SEQUENTIAL);
    size_t nwords = CH_STREAM_CHUNK_WORDS + 64;
    u16 *buf = nullptr;
    if (reuse) {
        if (!g_stream_reuse_buf) {
            g_stream_reuse_buf = (u16 *)xalloc(nwords * sizeof(u16), 64);
            pretouch(g_stream_reuse_buf, nwords * sizeof(u16));
        }
        buf = g_stream_reuse_buf;
        out->owned = 0;
    } else {
        buf = (u16 *)xalloc(nwords * sizeof(u16), 64);
        out->owned = 1;
    }
    out->fd = fd;
    out->file_size = fsz;
    out->hdr_off = hdr;
    out->file_pos = hdr;
    out->buf = buf;
    out->cap = CH_STREAM_CHUNK_WORDS;
    out->len = 0;
    out->pos = 0;
    out->eof = 0;
    return 0;
}

extern "C" int ch_stream_refill(RawStreamC *s) {
    if (s->eof) return 0;
    i64 keep = s->len - s->pos;
    if (keep > 0 && s->pos > 0) memmove(s->buf, s->buf + s->pos, (size_t)keep * 2);
    s->len = keep > 0 ? keep : 0;
    s->pos = 0;
    size_t want_bytes = (size_t)(s->cap - s->len) * 2;
    size_t rem_file = (s->file_size > s->file_pos) ? (s->file_size - s->file_pos) : 0;
    if (want_bytes > rem_file) want_bytes = rem_file;
    want_bytes &= ~(size_t)1;
    if (want_bytes == 0) { s->eof = 1; return 0; }
    u8 *dst = (u8 *)(s->buf + s->len);
    size_t got = 0;
    while (got < want_bytes) {
        ssize_t r = pread(s->fd, dst + got, want_bytes - got, (off_t)(s->file_pos + got));
        if (r <= 0) { s->eof = 1; break; }
        got += (size_t)r;
    }
    s->file_pos += got;
    s->len += (i64)(got / 2);
    if (s->file_pos + 1 >= s->file_size) s->eof = 1;
    memset(s->buf + s->len, 0, 32);
    return got > 0;
}

extern "C" void ch_stream_close(RawStreamC *s) {
    if (s->fd >= 0) close(s->fd);
    if (s->owned && s->buf) free(s->buf);
    memset(s, 0, sizeof(*s));
    s->fd = -1;
}

extern "C" i64 ch_find_first_high(const u16 *w, i64 n) {
    i64 i = 0;
    const __m512i v8 = _mm512_set1_epi16(8);
    while (n - i >= 32) {
        u32 m = (u32)_mm512_cmpeq_epi16_mask(_mm512_srli_epi16(_mm512_loadu_si512(w + i), 12), v8);
        if (m) return i + (i64)__builtin_ctz(m);
        i += 32;
    }
    while (i < n && (w[i] >> 12) != 8) ++i;
    return i;
}

extern "C" i64 ch_find_first_ts(const u16 *w, i64 n, i64 f0, int H, int W) {
    if (f0 >= n) return CH_IMAX;
    int hv0 = (int)(w[f0] & 0xFFFu);
    int prev = (hv0 > 0) ? (hv0 - 1) : 1;
    i64 loops = 0, base = 0, low = 0;
    int rv = 0, hasvb = 0, g = 0; u32 vbc = 0;
    for (i64 i = f0; i < n; ) {
        u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
        if (ty <= 1) { rv = (ty == 0) && (c < (u32)H); ++i; }
        else if (ty == 2) { if (rv && (c & 0x7FFu) < (u32)W) return base + low; ++i; }
        else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
        else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
            if (rv) {
                int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                if (hasvb && bx + 32 <= W) {
                    u32 m = c | ((u32)(w[i+1]&0xFFFu)<<12) | ((u32)(w[i+2]&0xFFu)<<24);
                    if (m) return base + low;
                }
            }
            i += 3;
        } else if (ty == 6) { low = c; ++i; }
        else if (ty == 8) {
            int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
            base = (loops << 24) | ((i64)hv << 12); ++i;
        } else ++i;
    }
    return CH_IMAX;
}

extern "C" i64 ch_find_last_ts_fast(const u16 *w, i64 n, i64 f0, int H, int W) {
    if (f0 >= n) return CH_IMIN;
    int hv0 = (int)(w[f0] & 0xFFFu);
    int pv = (hv0 > 0) ? (hv0 - 1) : 1;
    i64 wraps = 0;
    const __m512i z8 = _mm512_set1_epi16(8);
    __m512i v_prev = _mm512_set1_epi16((short)(0x8000 | pv));
    i64 i = f0;
    for (; i + 128 <= n; i += 128) {
        __m512i v0 = _mm512_loadu_si512(w + i);
        __m512i v1 = _mm512_loadu_si512(w + i + 32);
        __m512i v2 = _mm512_loadu_si512(w + i + 64);
        __m512i v3 = _mm512_loadu_si512(w + i + 96);
        __mmask32 m0 = _mm512_cmpeq_epi16_mask(_mm512_srli_epi16(v0, 12), z8);
        __mmask32 m1 = _mm512_cmpeq_epi16_mask(_mm512_srli_epi16(v1, 12), z8);
        __mmask32 m2 = _mm512_cmpeq_epi16_mask(_mm512_srli_epi16(v2, 12), z8);
        __mmask32 m3 = _mm512_cmpeq_epi16_mask(_mm512_srli_epi16(v3, 12), z8);
        u32 c0 = (u32)_mm512_mask_cmpneq_epi16_mask(m0, v0, v_prev);
        u32 c1 = (u32)_mm512_mask_cmpneq_epi16_mask(m1, v1, v_prev);
        u32 c2 = (u32)_mm512_mask_cmpneq_epi16_mask(m2, v2, v_prev);
        u32 c3 = (u32)_mm512_mask_cmpneq_epi16_mask(m3, v3, v_prev);
        if (__builtin_expect((c0 | c1 | c2 | c3) != 0, 0)) {
            u32 ms[4] = {(u32)m0, (u32)m1, (u32)m2, (u32)m3};
            for (int k = 0; k < 4; ++k) {
                u32 mm = ms[k];
                while (mm) {
                    unsigned lane = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                    int hv = (int)(w[i + k * 32 + lane] & 0xFFFu);
                    if (pv >= hv + 2048) ++wraps;
                    pv = hv;
                }
            }
            v_prev = _mm512_set1_epi16((short)(0x8000 | pv));
        }
    }
    for (; i < n; ++i) if ((w[i] >> 12) == 8) { int hv = (int)(w[i] & 0xFFFu); if (pv >= hv + 2048) ++wraps; pv = hv; }
    i64 tail = ch_tail_seek(w, n, 4096);
    if (tail < f0) tail = f0;
    i64 w_tail = wraps;
    int cur_h = pv;
    for (i64 k = n - 1; k >= tail; --k) {
        if ((w[k] >> 12) == 8) {
            int hv = (int)(w[k] & 0xFFFu);
            if (hv >= cur_h + 2048) --w_tail;
            cur_h = hv;
        }
    }
    int pv2 = (int)(w[tail] & 0xFFFu);
    i64 lp2 = w_tail, bs2 = (lp2 << 24) | ((i64)pv2 << 12), lw2 = 0;
    int rv2 = 0, hv2 = 0, g2 = 0; u32 vb2 = 0; i64 tmax = CH_IMIN;
    for (i64 k = tail; k < n; ) {
        u32 wd = w[k], ty = wd >> 12, c = wd & 0xFFFu;
        if (ty <= 1) { rv2 = (ty == 0) && (c < (u32)H); ++k; }
        else if (ty == 2) { if (rv2 && (c & 0x7FFu) < (u32)W) { i64 tt = bs2 + lw2; if (tt > tmax) tmax = tt; } ++k; }
        else if (ty == 3) { hv2 = 1; vb2 = c; g2 = 0; ++k; }
        else if (ty == 4 && k + 2 < n && (w[k+1]>>12)==4 && (w[k+2]>>12)==5) {
            if (rv2) { int bx = (int)(vb2 & 0x7FFu) + 32 * g2; ++g2; if (hv2 && bx + 32 <= W) {
                u32 m = c | ((u32)(w[k+1]&0xFFFu)<<12) | ((u32)(w[k+2]&0xFFu)<<24);
                if (m) { i64 tt = bs2 + lw2; if (tt > tmax) tmax = tt; }
            }} k += 3;
        } else if (ty == 6) { lw2 = c; ++k; }
        else if (ty == 8) {
            int hv = (int)c; if (pv2 >= hv + 2048) ++lp2; if (hv != pv2) lw2 = 0; pv2 = hv;
            bs2 = (lp2 << 24) | ((i64)hv << 12); ++k;
        } else ++k;
    }
    return tmax;
}

extern "C" i64 ch_tail_seek(const u16 *w, i64 n, i64 horizon_us) {
    if (n <= 0) return 0;
    i64 i = n - 1;
    while (i >= 0 && (w[i] >> 12) != 8) --i;
    if (i < 0) return 0;
    int cur_hi = (int)(w[i] & 0xFFFu);
    i64 elapsed = 0, target = horizon_us + 8192;
    int saw_vec = 0;
    const __m512i z4 = _mm512_set1_epi16(4), z8 = _mm512_set1_epi16(8);
    while (i > 0 && elapsed < target) {
        if (i >= 32) {
            i64 blk = i - 32;
            __m512i ty = _mm512_srli_epi16(_mm512_loadu_si512(w + blk), 12);
            if (_mm512_cmpeq_epi16_mask(ty, z4)) saw_vec = 1;
            u32 m8 = (u32)_mm512_cmpeq_epi16_mask(ty, z8);
            if (!m8) { i = blk; continue; }
            while (m8) {
                unsigned lane = 31u - (unsigned)__builtin_clz(m8);
                m8 ^= (1u << lane);
                int hv = (int)(w[blk + lane] & 0xFFFu);
                if (hv != cur_hi) {
                    int diff = cur_hi - hv;
                    if (diff < -2048) diff += 4096;
                    else if (diff > 2048) diff -= 4096;
                    elapsed += (i64)diff << 12;
                    cur_hi = hv;
                    if (elapsed >= target) { i = blk + lane; goto found_t; }
                }
            }
            i = blk;
        } else {
            --i; u32 ty = w[i] >> 12; if (ty == 4) saw_vec = 1;
            if (ty == 8) {
                int hv = (int)(w[i] & 0xFFFu);
                if (hv != cur_hi) {
                    int diff = cur_hi - hv;
                    if (diff < -2048) diff += 4096; else if (diff > 2048) diff -= 4096;
                    elapsed += (i64)diff << 12; cur_hi = hv;
                }
            }
        }
    }
found_t:;
    int seen_y = 0, seen_vb = !saw_vec, seen_hi = 0;
    while (i > 0 && !(seen_y && seen_vb && seen_hi)) {
        --i; u32 ty = w[i] >> 12;
        if (ty <= 1) seen_y = 1;
        else if (ty == 3) seen_vb = 1;
        else if (ty == 8 && seen_y && seen_vb) seen_hi = 1;
    }
    while (i > 0 && (w[i] >> 12) != 8) --i;
    return i;
}

extern "C" i64 ch_tail_seek_aligned(const u16 *w, i64 n, i64 f0, i64 horizon_us, i64 *p_hor_out) {
    if (p_hor_out) *p_hor_out = f0;
    if (n <= f0 + 4) return f0;
    i64 pop_lo = n - 8388608;
    if (pop_lo < f0) pop_lo = f0;
    ch_madvise_populate(w + pop_lo, (size_t)(n - pop_lo) * 2);
    auto ensure_pop = [&](i64 pos) {
        if (__builtin_expect(pos <= pop_lo && pop_lo > f0, 0)) {
            ch_madvise_populate(w + f0, (size_t)(pop_lo - f0) * 2);
            pop_lo = f0;
        }
    };
    i64 i = n - 1;
    while (i > f0 && (w[i] >> 12) != 8) { ensure_pop(i); --i; }
    if (i <= f0) return f0;
    int cur_hi = (int)(w[i] & 0xFFFu);
    i64 elapsed = 0, target = horizon_us + 8192;
    int saw_vec = 0;
    const __m512i z4 = _mm512_set1_epi16(4), z8 = _mm512_set1_epi16(8);
    while (i > f0 && elapsed < target) {
        ensure_pop(i - 64);
        if (i - f0 >= 32) {
            i64 blk = i - 32;
            __m512i ty = _mm512_srli_epi16(_mm512_loadu_si512(w + blk), 12);
            if (_mm512_cmpeq_epi16_mask(ty, z4)) saw_vec = 1;
            u32 m8 = (u32)_mm512_cmpeq_epi16_mask(ty, z8);
            if (!m8) { i = blk; continue; }
            while (m8) {
                unsigned lane = 31u - (unsigned)__builtin_clz(m8);
                m8 ^= (1u << lane);
                int hv = (int)(w[blk + lane] & 0xFFFu);
                if (hv != cur_hi) {
                    int diff = cur_hi - hv;
                    if (diff < -2048) diff += 4096;
                    else if (diff > 2048) diff -= 4096;
                    elapsed += (i64)diff << 12;
                    cur_hi = hv;
                    if (elapsed >= target) { i = blk + lane; goto found_aligned; }
                }
            }
            i = blk;
        } else {
            --i; u32 ty = w[i] >> 12; if (ty == 4) saw_vec = 1;
            if (ty == 8) {
                int hv = (int)(w[i] & 0xFFFu);
                if (hv != cur_hi) {
                    int diff = cur_hi - hv;
                    if (diff < -2048) diff += 4096; else if (diff > 2048) diff -= 4096;
                    elapsed += (i64)diff << 12; cur_hi = hv;
                }
            }
        }
    }
found_aligned:;
    if (elapsed < target || i <= f0) return f0;
    if (p_hor_out) *p_hor_out = i;
    int seen_y = 0, seen_vb = !saw_vec;
    int last_hi = -1;
    i64 last_hi_pos = i;
    while (i > f0) {
        ensure_pop(i - 1);
        --i;
        u32 ty = w[i] >> 12;
        if (ty <= 1) seen_y = 1;
        else if (ty == 3) seen_vb = 1;
        else if (ty == 8 && seen_y && seen_vb) {
            int hv = (int)(w[i] & 0xFFFu);
            if (last_hi < 0) { last_hi = hv; last_hi_pos = i; }
            else if (hv != last_hi) return last_hi_pos;
            else last_hi_pos = i;
        }
    }
    return f0;
}

struct LightSum {
    u16 last_y_word, last_vb_word;
    u8  has_y, has_vb, has_th, int_chg, non_mono, tl_non_mono;
    u16 first_th, last_th;
    i32 wraps, tl_any, tl_af, tl_al, first_tl, first_tl_af, last_tl_bf, g_inc[2];
};

struct LightArg {
    const u16 *w;
    i64 n, base_off, nseg;
    int seg, H, W;
    LightSum *sums;
};

static void light_scan_w(int tid, int nt, void *a_) {
    LightArg *arg = (LightArg *)a_;
    const u16 *w = arg->w;
    const i64 n = arg->n, base_off = arg->base_off;
    const int H = arg->H;
    const i64 j0 = arg->nseg * tid / nt, j1 = arg->nseg * (tid + 1) / nt;
    const __m512i z2 = _mm512_set1_epi16(2), z3 = _mm512_set1_epi16(3), z4 = _mm512_set1_epi16(4), z5 = _mm512_set1_epi16(5);
    const __m512i z6 = _mm512_set1_epi16(6), z8 = _mm512_set1_epi16(8), zH = _mm512_set1_epi16((short)H);
    const __m512i sh0 = _mm512_load_si512(CH_LUTS.sh[0]);

    for (i64 j = j0; j < j1; ++j) {
        LightSum s; memset(&s, 0, sizeof(s));
        s.tl_any = -1; s.tl_af = -1; s.tl_al = -1; s.first_tl = -1; s.first_tl_af = -1; s.last_tl_bf = -1;
        i64 a = base_off + j * arg->seg;
        i64 b = a + arg->seg; if (b > n) b = n;
        if (a >= b) { arg->sums[j] = s; continue; }
        int rv0 = 0, rv1 = 1, g0 = 0, g1 = 0, row_valid = 0, prev_th = -1;
        u8 has_y = 0, has_vb = 0, has_th = 0, int_chg = 0, tl_nm = 0;
        u16 last_y = 0, last_vb = 0;
        i32 tl_any = -1, tl_af = -1, tl_al = -1, first_tl = -1, first_tl_af = -1, last_tl_bf = -1, cur_tl = -1;
        i64 i = a;
        __m512i v_prev_hi = _mm512_set1_epi16(0);

        while (i + 34 <= b) {
            __m512i v = _mm512_loadu_si512(w + i);
            __m512i ty = _mm512_srli_epi16(v, 12);
            u32 m_row = (u32)_mm512_cmplt_epi16_mask(ty, z2);
            u32 bad = m_row & ~(u32)_mm512_cmplt_epi16_mask(v, zH);
            u32 m_8 = (u32)_mm512_cmpeq_epi16_mask(ty, z8);
            u32 m_8_chg = has_th ? (u32)_mm512_mask_cmpneq_epi16_mask((__mmask32)m_8, v, v_prev_hi) : m_8;
            u32 m_4 = (u32)_mm512_cmpeq_epi16_mask(ty, z4);
            if (__builtin_expect((bad | m_8_chg) == 0 && (!m_4 || (has_y && row_valid)), 1)) {
                if (m_row) { has_y = 1; last_y = w[i + (31u - (unsigned)__builtin_clz(m_row))]; row_valid = 1; rv0 = rv1 = 1; }
                u32 m_6 = (u32)_mm512_cmpeq_epi16_mask(ty, z6);
                if (m_6) {
                    u32 k6 = (u32)__builtin_popcount(m_6);
                    u32 f_idx = (u32)__builtin_ctz(m_6);
                    u32 l_idx = 31u - (u32)__builtin_clz(m_6);
                    i32 first6 = (i32)(w[i + f_idx] & 0xFFFu);
                    i32 last6 = (i32)(w[i + l_idx] & 0xFFFu);
                    if (!has_th) {
                        if (first_tl < 0) first_tl = first6;
                        last_tl_bf = last6;
                    } else if (!int_chg && first_tl_af < 0) {
                        first_tl_af = first6;
                    }
                    if (cur_tl >= 0 && first6 < cur_tl) tl_nm = 1;
                    if (k6 > 1) {
                        __m512i v6 = _mm512_maskz_compress_epi16((__mmask32)m_6, v);
                        __m512i v6p = _mm512_permutexvar_epi16(sh0, v6);
                        __mmask32 cm = (__mmask32)(((1ULL << k6) - 1ULL) & ~1ULL);
                        if (_mm512_mask_cmplt_epu16_mask(cm, v6, v6p)) tl_nm = 1;
                    }
                    cur_tl = last6;
                    tl_any = cur_tl; if (has_th) tl_af = cur_tl; if (int_chg) tl_al = cur_tl;
                }
                u32 m_3 = (u32)_mm512_cmpeq_epi16_mask(ty, z3);
                if (!m_4) {
                    if (m_3) { has_vb = 1; last_vb = w[i + (31u - (unsigned)__builtin_clz(m_3))]; g0 = g1 = 0; }
                } else {
                    u64 f4 = (u64)m_4 | ((u64)((w[i+32]>>12)==4)<<32) | ((u64)((w[i+33]>>12)==4)<<33);
                    u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)((w[i+32]>>12)==5)<<32) | ((u64)((w[i+33]>>12)==5)<<33);
                    u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                    if (m_3) {
                        unsigned lb = 31u - (unsigned)__builtin_clz(m_3);
                        has_vb = 1; last_vb = w[i + lb];
                        int after = (lb < 31u) ? (int)__builtin_popcount(m_vec >> (lb + 1)) : 0;
                        g0 = g1 = after;
                    } else {
                        int cnt = (int)__builtin_popcount(m_vec);
                        g0 += cnt; g1 += cnt;
                    }
                }
                i += 32; continue;
            }
            i64 lim = i + 32;
            while (i < lim) {
                u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
                if (ty <= 1) { has_y = 1; last_y = (u16)wd; row_valid = (ty == 0) && (c < (u32)H); rv0 = rv1 = row_valid; ++i; }
                else if (ty == 3) { has_vb = 1; last_vb = (u16)wd; g0 = g1 = 0; ++i; }
                else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) { g0 += rv0; g1 += rv1; i += 3; }
                else if (ty == 6) {
                    i32 c6 = (i32)c;
                    if (!has_th) {
                        if (first_tl < 0) first_tl = c6;
                        last_tl_bf = c6;
                    } else if (!int_chg && first_tl_af < 0) {
                        first_tl_af = c6;
                    }
                    if (cur_tl >= 0 && c6 < cur_tl) tl_nm = 1;
                    cur_tl = c6;
                    tl_any = c6; if (has_th) tl_af = c6; if (int_chg) tl_al = c6; ++i;
                }
                else if (ty == 8) {
                    int hv = (int)c;
                    if (!has_th) { has_th = 1; s.first_th = (u16)hv; s.last_th = (u16)hv; prev_th = hv; cur_tl = -1; v_prev_hi = _mm512_set1_epi16((short)(0x8000 | hv)); }
                    else if (hv != prev_th) {
                        int wr = (prev_th >= hv + 2048); if (hv < prev_th && !wr) s.non_mono = 1;
                        s.wraps += wr; int_chg = 1; tl_al = -1; cur_tl = 0; prev_th = hv; s.last_th = (u16)hv;
                        v_prev_hi = _mm512_set1_epi16((short)(0x8000 | hv));
                    } ++i;
                } else ++i;
            }
        }
        while (i < b) {
            u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
            if (ty <= 1) { has_y = 1; last_y = (u16)wd; row_valid = (ty == 0) && (c < (u32)H); rv0 = rv1 = row_valid; ++i; }
            else if (ty == 3) { has_vb = 1; last_vb = (u16)wd; g0 = g1 = 0; ++i; }
            else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) { g0 += rv0; g1 += rv1; i += 3; }
            else if (ty == 6) {
                i32 c6 = (i32)c;
                if (!has_th) {
                    if (first_tl < 0) first_tl = c6;
                    last_tl_bf = c6;
                } else if (!int_chg && first_tl_af < 0) {
                    first_tl_af = c6;
                }
                if (cur_tl >= 0 && c6 < cur_tl) tl_nm = 1;
                cur_tl = c6;
                tl_any = c6; if (has_th) tl_af = c6; if (int_chg) tl_al = c6; ++i;
            }
            else if (ty == 8) {
                int hv = (int)c;
                if (!has_th) { has_th = 1; s.first_th = (u16)hv; s.last_th = (u16)hv; prev_th = hv; cur_tl = -1; }
                else if (hv != prev_th) {
                    int wr = (prev_th >= hv + 2048); if (hv < prev_th && !wr) s.non_mono = 1;
                    s.wraps += wr; int_chg = 1; tl_al = -1; cur_tl = 0; prev_th = hv; s.last_th = (u16)hv;
                } ++i;
            } else ++i;
        }
        s.has_y = has_y; s.last_y_word = last_y;
        s.has_vb = has_vb; s.last_vb_word = last_vb;
        s.has_th = has_th; s.int_chg = int_chg; s.tl_non_mono = tl_nm;
        s.tl_any = tl_any; s.tl_af = tl_af; s.tl_al = tl_al; s.first_tl = first_tl;
        s.first_tl_af = first_tl_af; s.last_tl_bf = last_tl_bf;
        s.g_inc[0] = g0; s.g_inc[1] = g1;
        arg->sums[j] = s;
    }
}

extern "C" void ch_light_index_build(ChainIndexC *idx, const u16 *w, i64 n, i64 start_off, int H, int W, int nt) {
    memset(idx, 0, sizeof(*idx));
    idx->w = w; idx->n = n; idx->seg = CH_SEG; idx->H = H; idx->W = W;
    i64 f0 = (start_off > 0) ? start_off : ch_find_first_high(w, n);
    if (f0 > n) f0 = n;
    idx->f0 = f0;
    i64 rem = n - f0;
    idx->nseg = (rem + CH_SEG - 1) / CH_SEG;
    if (idx->nseg <= 0) idx->nseg = 1;
    idx->ent  = (ChainEnt *)xalloc((size_t)idx->nseg * sizeof(ChainEnt), 64);
    idx->segt = (i64 *)xalloc((size_t)idx->nseg * sizeof(i64), 64);
    LightSum *sums = (LightSum *)xalloc((size_t)idx->nseg * sizeof(LightSum), 64);

    LightArg arg = {w, n, f0, idx->nseg, CH_SEG, H, W, sums};
    ch_pool_run(nt, light_scan_w, &arg);

    int hv0 = (f0 < n) ? (int)(w[f0] & 0xFFFu) : 0;
    int init_prev = (hv0 > 0) ? (hv0 - 1) : 1;
    i64 loops = 0, base = 0, low = 0; int prev = init_prev, g = 0;
    u16 y_word = 0, vb_word = 0; u8 has_y = 0, has_vb = 0, has_th = 0;
    int mono = 1, strict_mono = 1;
    for (i64 j = 0; j < idx->nseg; ++j) {
        idx->ent[j] = {base, loops, low, prev, g, y_word, vb_word, has_y, has_vb, has_th, 0};
        idx->segt[j] = has_th ? (base + low) : CH_IMIN;
        const LightSum *s = &sums[j];
        if (s->non_mono) { mono = 0; strict_mono = 0; }
        if (s->tl_non_mono) strict_mono = 0;
        if (has_th && s->first_tl >= 0 && (i64)s->first_tl < low) strict_mono = 0;
        int entry_rv = has_y && ((y_word >> 12) == 0) && ((y_word & 0xFFFu) < (u32)H);
        g = s->has_vb ? s->g_inc[entry_rv] : (g + s->g_inc[entry_rv]);
        if (s->has_y) { has_y = 1; y_word = s->last_y_word; }
        if (s->has_vb) { has_vb = 1; vb_word = s->last_vb_word; }
        if (!s->has_th) { if (s->tl_any >= 0) low = s->tl_any; }
        else {
            int first_hv = (int)s->first_th;
            int wr = (prev >= first_hv + 2048);
            if (has_th && first_hv < prev && !wr) { mono = 0; strict_mono = 0; }
            loops += (i64)wr + (i64)s->wraps;
            int first_chg = (first_hv != prev);
            if (has_th && !first_chg) {
                i64 pre_low = (s->last_tl_bf >= 0) ? (i64)s->last_tl_bf : low;
                if (s->first_tl_af >= 0 && (i64)s->first_tl_af < pre_low) strict_mono = 0;
            }
            prev = (int)s->last_th;
            base = (loops << 24) | ((i64)prev << 12);
            has_th = 1;
            if (s->int_chg) low = (s->tl_al >= 0) ? (i64)s->tl_al : 0;
            else if (first_chg) low = (s->tl_af >= 0) ? (i64)s->tl_af : 0;
            else if (s->tl_any >= 0) low = (i64)s->tl_any;
        }
    }
    idx->is_mono = mono;
    idx->is_strict_mono = strict_mono;
    free(sums);

    idx->t_first = ch_find_first_ts(w, n, f0, H, W);
    idx->t_last = CH_IMIN;
    for (i64 j = idx->nseg - 1; j >= 0 && idx->t_last == CH_IMIN; --j) {
        const ChainEnt &e = idx->ent[j];
        i64 a = f0 + j * CH_SEG, b = a + CH_SEG; if (b > n) b = n;
        i64 lp = e.loops, bs = e.base, lw = e.low; int pv = e.hv, gg = e.g;
        int rv = e.has_y && ((e.y_word >> 12) == 0) && ((e.y_word & 0xFFFu) < (u32)H);
        int hv_b = e.has_vb; u32 vbc = e.vb_word & 0xFFFu;
        for (i64 i = a; i < b; ) {
            u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
            if (ty <= 1) { rv = (ty == 0) && (c < (u32)H); ++i; }
            else if (ty == 2) { if (rv && (c & 0x7FFu) < (u32)W) { i64 tt = bs + lw; if (tt > idx->t_last) idx->t_last = tt; } ++i; }
            else if (ty == 3) { hv_b = 1; vbc = c; gg = 0; ++i; }
            else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                if (rv) {
                    int bx = (int)(vbc & 0x7FFu) + 32 * gg; ++gg;
                    if (hv_b && bx + 32 <= W) {
                        u32 m = c | ((u32)(w[i+1]&0xFFFu)<<12) | ((u32)(w[i+2]&0xFFu)<<24);
                        if (m) { i64 tt = bs + lw; if (tt > idx->t_last) idx->t_last = tt; }
                    }
                } i += 3;
            } else if (ty == 6) { lw = c; ++i; }
            else if (ty == 8) {
                int hv = (int)c; if (pv >= hv + 2048) ++lp; if (hv != pv) lw = 0; pv = hv;
                bs = (lp << 24) | ((i64)hv << 12); ++i;
            } else ++i;
        }
    }
}

extern "C" void ch_light_index_free(ChainIndexC *idx) {
    free(idx->ent); free(idx->segt);
    memset(idx, 0, sizeof(*idx));
}

extern "C" void ch_index_blocks(const ChainIndexC *idx, i64 T0, i64 T1, i64 *j0_out, i64 *j1_out) {
    if (T0 == CH_IMIN && T1 == CH_IMAX) { *j0_out = 0; *j1_out = idx->nseg; return; }
    const i64 *s = idx->segt;
    const i64 pad = idx->is_strict_mono ? 0 : 4096;
    i64 lo = 0, hi = idx->nseg;
    if (T0 != CH_IMIN) {
        i64 l = 0, r = idx->nseg;
        i64 thr = T0 - pad;
        while (l < r) { i64 m = (l + r) >> 1; if (s[m] == CH_IMIN || s[m] < thr) l = m + 1; else r = m; }
        lo = l - 1;
    }
    if (T1 != CH_IMAX) {
        i64 l = 0, r = idx->nseg;
        i64 thr = T1 + pad;
        while (l < r) { i64 m = (l + r) >> 1; if (s[m] == CH_IMIN || s[m] < thr) l = m + 1; else r = m; }
        hi = idx->is_strict_mono ? l : (l + 1);
    }
    if (lo < 0) lo = 0;
    if (hi > idx->nseg) hi = idx->nseg;
    *j0_out = lo; *j1_out = hi;
}
