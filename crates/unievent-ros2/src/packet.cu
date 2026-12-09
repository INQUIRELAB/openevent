typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef long long i64;

#define PT 256
#define PS 4
#define PNS 4

struct PState {
    u64 high;
    u32 low, y, bx, pol, valid, pad;
    i64 tmax;
    u64 drop;
    u64 events;
};

struct PSum {
    u32 thh, thf, thl, thr;
    int tl, y, vb;
    u32 off;
};

__device__ __forceinline__ u64 p_gt() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ bool p_roll(u32 t, u32 last) { return t < last && last - t > 10; }

__device__ __forceinline__ u64 p_high(u32 v, u64 high) {
    u32 last = (u32)((high >> 12) & 0xFFF);
    if (p_roll(v, last)) high += 1ULL << 24;
    return (high & ~0xFFFFFFULL) | ((u64)v << 12);
}

__device__ __forceinline__ PSum p_id() {
    PSum r;
    r.thh = 0; r.thf = 0; r.thl = 0; r.thr = 0; r.tl = -1; r.y = -1; r.vb = -1; r.off = 0;
    return r;
}

__device__ __forceinline__ PSum p_cmb(const PSum &a, const PSum &b) {
    PSum r;
    r.thh = a.thh | b.thh;
    r.thf = a.thh ? a.thf : b.thf;
    r.thl = b.thh ? b.thl : a.thl;
    r.thr = a.thr + b.thr + ((a.thh && b.thh && p_roll(b.thf, a.thl)) ? 1u : 0u);
    r.tl = b.tl >= 0 ? b.tl : a.tl;
    r.y = b.y >= 0 ? b.y : a.y;
    if (b.vb >= 0) { r.vb = b.vb; r.off = b.off; } else { r.vb = a.vb; r.off = a.off + b.off; }
    return r;
}

__device__ __forceinline__ void p_apply(PState &s, const PSum &p) {
    if (p.thh) {
        u64 rolls = (s.high >> 24) + p.thr + (p_roll(p.thf, (u32)((s.high >> 12) & 0xFFF)) ? 1 : 0);
        s.high = (rolls << 24) | ((u64)p.thl << 12);
    }
    if (p.tl >= 0) s.low = (u32)p.tl;
    if (p.y >= 0) s.y = (u32)p.y;
    if (p.vb >= 0) { s.bx = ((u32)p.vb & 0x7FF) + p.off; s.pol = ((u32)p.vb >> 11) & 1; }
    else s.bx = s.bx + p.off;
    s.bx &= 0xFFFF;
}

struct PFill {
    u32 *hist;
    int w, h, b;
    i64 win, kopen;
    u64 plane;
};

struct PTc {
    i64 t, k;
    int bin;
};

__device__ __forceinline__ void p_emit(const PFill &f, PTc &c, u32 x, u32 y, u32 p, u64 t, i64 &tmax, u64 &drop, u64 &ev) {
    i64 ti = (i64)t;
    if (ti != c.t) {
        c.t = ti;
        i64 rel = ti - f.kopen * f.win;
        if (f.kopen >= 0 && rel >= 0 && rel < 2 * f.win) {
            u32 r = (u32)rel, w = (u32)f.win;
            u32 hi = r >= w ? 1u : 0u;
            r -= hi * w;
            c.k = f.kopen + hi;
            c.bin = (int)((r * (u32)f.b) / w);
        } else {
            c.k = ti / f.win;
            c.bin = (int)((ti - c.k * f.win) * f.b / f.win);
        }
        tmax = max(tmax, ti);
    }
    i64 k = c.k;
    if (f.kopen < 0 || (k >= f.kopen && k <= f.kopen + 1)) {
        atomicAdd(&f.hist[(u64)(k & (PNS - 1)) * f.plane + (((u64)(p * f.b + c.bin) * f.h + y) * f.w + x)], 1u);
        ++ev;
    } else {
        ++drop;
    }
}

__device__ __forceinline__ PSum p_seg(const u16 *w, i64 a, i64 e) {
    PSum m = p_id();
    for (i64 i = a; i < e; ++i) {
        u32 c = (u32)w[i] >> 12, v = (u32)w[i] & 0xFFF;
        switch (c) {
        case 0: m.y = (int)(v & 0x7FF); break;
        case 3: m.vb = (int)v; m.off = 0; break;
        case 4: m.off += 12; break;
        case 5: m.off += 8; break;
        case 6: m.tl = (int)v; break;
        case 8:
            if (!m.thh) { m.thh = 1; m.thf = v; } else if (p_roll(v, m.thl)) ++m.thr;
            m.thl = v;
            break;
        default: break;
        }
    }
    return m;
}

__device__ __forceinline__ PSum p_shup(const PSum &a, int d) {
    PSum r;
    r.thh = __shfl_up_sync(0xFFFFFFFFu, a.thh, d);
    r.thf = __shfl_up_sync(0xFFFFFFFFu, a.thf, d);
    r.thl = __shfl_up_sync(0xFFFFFFFFu, a.thl, d);
    r.thr = __shfl_up_sync(0xFFFFFFFFu, a.thr, d);
    r.tl = __shfl_up_sync(0xFFFFFFFFu, a.tl, d);
    r.y = __shfl_up_sync(0xFFFFFFFFu, a.y, d);
    r.vb = __shfl_up_sync(0xFFFFFFFFu, a.vb, d);
    r.off = __shfl_up_sync(0xFFFFFFFFu, a.off, d);
    return r;
}

__device__ __forceinline__ PSum p_scan(PSum *sh, PSum m, PSum &total) {
    int t = threadIdx.x, ln = t & 31, wp = t >> 5;
    PSum x = m;
    for (int d = 1; d < 32; d <<= 1) {
        PSum o = p_shup(x, d);
        if (ln >= d) x = p_cmb(o, x);
    }
    if (ln == 31) sh[wp] = x;
    __syncthreads();
    if (wp == 0) {
        PSum y = ln < PT / 32 ? sh[ln] : p_id();
        for (int d = 1; d < PT / 32; d <<= 1) {
            PSum o = p_shup(y, d);
            if (ln >= d) y = p_cmb(o, y);
        }
        if (ln < PT / 32) sh[PT / 32 + ln] = y;
    }
    __syncthreads();
    PSum ex = p_shup(x, 1);
    if (ln == 0) ex = p_id();
    if (wp > 0) ex = p_cmb(sh[PT / 32 + wp - 1], ex);
    total = sh[PT / 32 + PT / 32 - 1];
    __syncthreads();
    return ex;
}

extern "C" __global__ void k_pre(const u16 *w, i64 n, PState *st, i64 *startp) {
    PState cs = *st;
    i64 i = 0;
    bool hh = false;
    for (; !cs.valid && i < n; i++) {
        u32 c = (u32)w[i] >> 12, v = (u32)w[i] & 0xFFF;
        if (c == 6) { cs.low = v; if (hh) cs.valid = 1; }
        else if (c == 8) { cs.high = p_high(v, cs.high); hh = true; }
    }
    *st = cs;
    *startp = i;
}

__device__ unsigned long long g_ph[8];

struct PSlot {
    PSum agg;
    u32 flag, pad[7];
};

struct PCtl {
    u32 ticket, done, pad[2];
    i64 tmax;
    unsigned long long drop, events;
};

struct PHost {
    PState st;
    u32 epoch, pad[3];
};

__device__ __forceinline__ void p_chunk(const u16 *w, i64 n, i64 start, int bk, int nb, PSlot *slots, PCtl *ctl, const PState *sin, PState *sout, PHost *host, u32 *hist, int W, int H, int B, i64 win, i64 kopen, u32 epoch, PSum *sh, u16 *sw, i64 &smax, unsigned long long &sdrop, unsigned long long &sev, bool vol) {
    int t = threadIdx.x;
    u64 q0 = t == 0 ? p_gt() : 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0;
    if (t == 0) { smax = -1; sdrop = 0; sev = 0; }
    i64 a0 = start + (i64)bk * PT * PS;
    for (int j = 0; j < PS; ++j) {
        i64 i = a0 + j * PT + t;
        sw[j * PT + t] = i < n ? (vol ? ((const volatile u16 *)w)[i] : w[i]) : (u16)0;
    }
    __syncthreads();
    if (t == 0) q1 = p_gt();
    i64 la = (i64)t * PS, le = min(la + PS, max(n - a0, (i64)0));
    PSum m = p_seg(sw, la, le);
    PSum agg;
    PSum ex = p_scan(sh, m, agg);
    if (t == 0) {
        slots[bk].agg = agg;
        __threadfence();
        atomicExch(&slots[bk].flag, epoch);
    }
    if (t == 0) q2 = p_gt();
    PSum pre = p_id();
    for (int base = 0; base < bk; base += PT) {
        int j = base + t;
        PSum x = p_id();
        if (j < bk) {
            while (atomicAdd(&slots[j].flag, 0u) != epoch) {}
            __threadfence();
            const volatile u32 *q = (const volatile u32 *)&slots[j].agg;
            u32 *d = (u32 *)&x;
            for (int k = 0; k < 8; ++k) d[k] = q[k];
        }
        PSum tot;
        p_scan(sh, x, tot);
        pre = p_cmb(pre, tot);
    }
    if (t == 0) q3 = p_gt();
    if (t == 0) q4 = p_gt();
    PState s;
    {
        const volatile PState *vi = (const volatile PState *)sin;
        s.high = vi->high; s.low = vi->low; s.y = vi->y; s.bx = vi->bx; s.pol = vi->pol; s.valid = vi->valid;
    }
    p_apply(s, pre);
    if (t == PT - 1 && bk == nb - 1) {
        PState f = s;
        p_apply(f, agg);
        sout->high = f.high; sout->low = f.low; sout->y = f.y; sout->bx = f.bx; sout->pol = f.pol; sout->valid = sin->valid;
    }
    p_apply(s, ex);
    PFill fl;
    fl.hist = hist; fl.w = W; fl.h = H; fl.b = B; fl.win = win; fl.kopen = kopen; fl.plane = (u64)2 * B * H * W;
    PTc tc;
    tc.t = -1; tc.k = 0; tc.bin = 0;
    i64 tmax = -1;
    u64 drop = 0, ev = 0;
    u64 high = s.high;
    u32 low = s.low, y = s.y, bx = s.bx, pol = s.pol;
    for (i64 i = la; i < le; ++i) {
        u32 c = (u32)sw[i] >> 12, v = (u32)sw[i] & 0xFFF;
        switch (c) {
        case 0: y = v & 0x7FF; break;
        case 2: {
            u32 x = v & 0x7FF;
            if (x < (u32)W && y < (u32)H) p_emit(fl, tc, x, y, (v >> 11) & 1, high | low, tmax, drop, ev);
            break;
        }
        case 3: bx = v & 0x7FF; pol = (v >> 11) & 1; break;
        case 4: case 5: {
            u32 nbit = c == 4 ? 12 : 8, m2 = v & (c == 4 ? 0xFFF : 0xFF);
            if (y < (u32)H) {
                while (m2) {
                    u32 bit = __ffs(m2) - 1;
                    m2 &= m2 - 1;
                    u32 ex = (bx + bit) & 0xFFFF;
                    if (ex < (u32)W) p_emit(fl, tc, ex, y, pol, high | low, tmax, drop, ev);
                }
            }
            bx = (bx + nbit) & 0xFFFF;
            break;
        }
        case 6: low = v; break;
        case 8: high = p_high(v, high); break;
        default: break;
        }
    }
    for (int d = 16; d; d >>= 1) {
        tmax = max(tmax, (i64)__shfl_down_sync(0xFFFFFFFFu, (long long)tmax, d));
        drop += __shfl_down_sync(0xFFFFFFFFu, (unsigned long long)drop, d);
        ev += __shfl_down_sync(0xFFFFFFFFu, (unsigned long long)ev, d);
    }
    if ((t & 31) == 0) {
        if (tmax >= 0) atomicMax(&smax, tmax);
        if (drop) atomicAdd(&sdrop, (unsigned long long)drop);
        if (ev) atomicAdd(&sev, (unsigned long long)ev);
    }
    __syncthreads();
    if (t == 0) q5 = p_gt();
    if (t == 0) {
        if (smax >= 0) atomicMax((long long *)&ctl->tmax, (long long)smax);
        if (sdrop) atomicAdd(&ctl->drop, sdrop);
        if (sev) atomicAdd(&ctl->events, sev);
        __threadfence();
        if (atomicAdd(&ctl->done, 1u) == (u32)nb - 1) {
            __threadfence();
            u64 st0 = *(volatile u64 *)&ctl->pad[0], q6 = p_gt();
            atomicAdd(&g_ph[0], q1 - q0);
            atomicAdd(&g_ph[1], q2 - q1);
            atomicAdd(&g_ph[2], q3 - q2);
            atomicAdd(&g_ph[3], q0 - st0);
            atomicAdd(&g_ph[4], q5 - q4);
            atomicAdd(&g_ph[5], q6 - q5);
            atomicAdd(&g_ph[6], (u64)nb);
            atomicAdd(&g_ph[7], 1ULL);
            volatile PState *o = (volatile PState *)sout;
            volatile PHost *h = (volatile PHost *)host;
            h->st.high = o->high; h->st.low = o->low; h->st.y = o->y; h->st.bx = o->bx; h->st.pol = o->pol; h->st.valid = o->valid;
            h->st.tmax = atomicAdd((unsigned long long *)&ctl->tmax, 0ULL);
            h->st.drop = atomicAdd(&ctl->drop, 0ULL);
            h->st.events = atomicAdd(&ctl->events, 0ULL);
            h->pad[0] = (u32)(p_gt() - *(volatile u64 *)&ctl->pad[0]);
            ctl->ticket = 0;
            ctl->done = 0;
            __threadfence_system();
            h->epoch = epoch;
            __threadfence_system();
        }
    }
}

extern "C" __global__ void __launch_bounds__(PT) k_one(const u16 *w, i64 n, const i64 *startp, PSlot *slots, PCtl *ctl, const PState *sin, PState *sout, PHost *host, u32 *hist, int W, int H, int B, i64 win, i64 kopen, u32 epoch, int vol) {
    __shared__ PSum sh[PT];
    __shared__ u16 sw[PT * PS];
    __shared__ int sbk;
    __shared__ i64 smax;
    __shared__ unsigned long long sdrop, sev;
    if (threadIdx.x == 0) {
        sbk = (int)atomicAdd(&ctl->ticket, 1u);
        if (sbk == 0) *(volatile u64 *)&ctl->pad[0] = p_gt();
    }
    __syncthreads();
    p_chunk(w, n, *startp, sbk, (int)gridDim.x, slots, ctl, sin, sout, host, hist, W, H, B, win, kopen, epoch, sh, sw, smax, sdrop, sev, vol != 0);
}

struct PLive {
    volatile u32 head, stop;
    volatile i64 n, kopen;
};

extern "C" __global__ void __launch_bounds__(PT) k_live(const u16 *w, PLive *q, PSlot *slots, PCtl *ctl, PState *st, PHost *host, u32 *hist, int W, int H, int B, i64 win, u32 last0) {
    __shared__ PSum sh[PT];
    __shared__ u16 sw[PT * PS];
    __shared__ i64 smax;
    __shared__ unsigned long long sdrop, sev;
    __shared__ u32 shead;
    __shared__ i64 sn, sk;
    u32 last = last0;
    int G = (int)gridDim.x;
    for (;;) {
        if (threadIdx.x == 0) {
            u32 h;
            while ((h = q->head) == last && !q->stop) {}
            __threadfence_system();
            shead = q->stop ? 0u : h;
            sn = q->n;
            sk = q->kopen;
        }
        __syncthreads();
        u32 ep = shead;
        if (ep == 0) return;
        last = ep;
        i64 n = sn, kopen = sk;
        int nb = (int)max((n + PT * PS - 1) / (PT * PS), (i64)1);
        PState *sin = st + (ep & 1), *sout = st + ((ep & 1) ^ 1);
        for (int c = blockIdx.x; c < nb; c += G)
            p_chunk(w, n, 0, c, nb, slots, ctl, sin, sout, host, hist, W, H, B, win, kopen, ep, sh, sw, smax, sdrop, sev, true);
        __syncthreads();
    }
}

struct PJob {
    volatile u32 head, pad;
    volatile i64 n, kopen;
};

extern "C" __global__ void __launch_bounds__(PT) k_live2(const u16 *w, PLive *q, PJob *job, PSlot *slots, PCtl *ctl, PState *st, PHost *host, u32 *hist, int W, int H, int B, i64 win, u32 last0) {
    __shared__ PSum sh[PT];
    __shared__ u16 sw[PT * PS];
    __shared__ i64 smax;
    __shared__ unsigned long long sdrop, sev;
    __shared__ u32 shead;
    __shared__ i64 sn, sk;
    u32 last = last0;
    int G = (int)gridDim.x;
    for (;;) {
        if (threadIdx.x == 0) {
            u32 h;
            if (blockIdx.x == 0) {
                while ((h = q->head) == last && !q->stop) {}
                *(volatile u64 *)&ctl->pad[0] = p_gt();
                __threadfence_system();
                u32 stop = q->stop;
                i64 n = q->n, k = q->kopen;
                h = stop ? 0u : h;
                if (h == 0 || n > (i64)PT * PS) {
                    job->head = 0xFFFFFFFFu;
                    __threadfence();
                    job->n = n;
                    job->kopen = k;
                    __threadfence();
                    job->head = h;
                }
                sn = n;
                sk = k;
                shead = h;
            } else {
                for (;;) {
                    while ((h = job->head) == last || h == 0xFFFFFFFFu) __nanosleep(32);
                    __threadfence();
                    sn = job->n;
                    sk = job->kopen;
                    __threadfence();
                    if (job->head == h) break;
                }
                shead = h;
            }
        }
        __syncthreads();
        u32 ep = shead;
        if (ep == 0) return;
        last = ep;
        i64 n = sn, kopen = sk;
        int nb = (int)max((n + PT * PS - 1) / (PT * PS), (i64)1);
        PState *sin = st + (ep & 1), *sout = st + ((ep & 1) ^ 1);
        for (int c = blockIdx.x; c < nb; c += G)
            p_chunk(w, n, 0, c, nb, slots, ctl, sin, sout, host, hist, W, H, B, win, kopen, ep, sh, sw, smax, sdrop, sev, true);
        __syncthreads();
    }
}

extern "C" __global__ void k_scatter(const u32 *idx, i64 n, u32 *hist) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&hist[idx[i]], 1u);
}

extern "C" __global__ void k_digest(const u32 *a, i64 n, u64 *out) {
    u64 s = 0, h = 0;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        u32 v = a[i];
        if (v) {
            u64 z = (u64)i * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL;
            z = (z ^ (z >> 31)) * 0xBF58476D1CE4E5B9ULL;
            z ^= z >> 29;
            s += v;
            h += z * v;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_down_sync(0xFFFFFFFF, s, o);
        h += __shfl_down_sync(0xFFFFFFFF, h, o);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&out[0], s);
        atomicAdd(&out[1], h);
    }
}
