struct Info { i64 f0, tmax, events; int flags, pad; };
struct S1 { i64 th, y, tl, vb; };
struct S2 { i64 wraps, ct, g; int reset, pad; };
struct S3 { i64 mx, ev, ft; };
struct Ctx {
    const u16 *w; i64 n, nseg; int seg, fmt;
    Ent *ent; i64 *ft, *mt, *te, *wmin, *wmax;
    Info *info;
    int H, W, Ho, Wo, f, closed; i64 L;
    const i64 *ends; i64 nends;
};

struct OpS1 {
    __device__ S1 operator()(const S1 &a, const S1 &b) const { return {max(a.th, b.th), max(a.y, b.y), max(a.tl, b.tl), max(a.vb, b.vb)}; }
};
struct OpS2 {
    __device__ S2 operator()(const S2 &a, const S2 &b) const { return {a.wraps + b.wraps, max(a.ct, b.ct), b.reset ? b.g : a.g + b.g, a.reset | b.reset, 0}; }
};
struct OpS3 {
    __device__ S3 operator()(const S3 &a, const S3 &b) const { return {max(a.mx, b.mx), a.ev + b.ev, min(a.ft, b.ft)}; }
};
struct OpMax {
    __device__ i64 operator()(i64 a, i64 b) const { return max(a, b); }
};

__device__ __forceinline__ S1 id1() { return {-1, -1, -1, -1}; }
__device__ __forceinline__ S2 id2() { return {0, -1, 0, 0, 0}; }
__device__ __forceinline__ S3 id3() { return {IMIN, 0, IMAX}; }

template <class T, class Op>
__device__ __forceinline__ T bscan(T v, T *sh, Op op) {
    int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int d = 1; d < TB; d <<= 1) {
        T o = t >= d ? op(sh[t - d], v) : v;
        __syncthreads();
        sh[t] = o;
        v = o;
        __syncthreads();
    }
    return v;
}

template <class T, class Op>
__device__ __forceinline__ void scan_one(const T *in, T *out, i64 nb, T id, Op op, T *sh) {
    i64 k = (nb + TB - 1) / TB, a = min(nb, (i64)threadIdx.x * k), b = min(nb, a + k);
    T s = id;
    for (i64 i = a; i < b; ++i) s = op(s, in[i]);
    bscan(s, sh, op);
    T r = threadIdx.x ? sh[threadIdx.x - 1] : id;
    for (i64 i = a; i < b; ++i) {
        T x = in[i];
        out[i] = r;
        r = op(r, x);
    }
}

extern "C" __global__ void k_init(Info *info) {
    info->f0 = IMAX;
    info->tmax = IMIN;
    info->events = 0;
    info->flags = 0;
}

extern "C" __global__ void k_p1(Ctx k, S1 *s1, S1 *agg) {
    __shared__ S1 sh[TB];
    __shared__ i64 fm;
    VW w(k.w, k.n);
    i64 j = (i64)blockIdx.x * TB + threadIdx.x;
    if (threadIdx.x == 0) fm = IMAX;
    S1 v = id1();
    i64 f = IMAX;
    if (j < k.nseg) {
        i64 a = j * k.seg, b = min(a + k.seg, k.n);
        for (i64 i = a; i < b; ++i) {
            u32 t = TY(i);
            if (t <= 1) v.y = i;
            else if (t == 6) v.tl = i;
            else if (t == 3) v.vb = i;
            else if (t == 8) { v.th = i; if (f == IMAX) f = i; }
        }
        s1[j] = v;
    }
    __syncthreads();
    if (f != IMAX) atomicMin(&fm, f);
    S1 r = bscan(v, sh, OpS1());
    if (threadIdx.x == TB - 1) agg[blockIdx.x] = r;
    if (threadIdx.x == 0 && fm != IMAX) atomicMin(&k.info->f0, fm);
}

extern "C" __global__ void k_s1(const S1 *agg, S1 *pre, i64 nb) {
    __shared__ S1 sh[TB];
    scan_one(agg, pre, nb, id1(), OpS1(), sh);
}

extern "C" __global__ void k_p2(Ctx k, const S1 *s1, const S1 *pre1, S2 *s2, S2 *agg) {
    __shared__ S1 sh[TB];
    __shared__ S2 sh2[TB];
    __shared__ int bad;
    VW w(k.w, k.n);
    i64 j = (i64)blockIdx.x * TB + threadIdx.x;
    if (threadIdx.x == 0) bad = 0;
    S1 v = j < k.nseg ? s1[j] : id1();
    bscan(v, sh, OpS1());
    S1 e = OpS1()(pre1[blockIdx.x], threadIdx.x ? sh[threadIdx.x - 1] : id1());
    i64 f0 = k.info->f0;
    if (e.y < f0) e.y = -1;
    if (e.tl < f0) e.tl = -1;
    if (e.vb < f0) e.vb = -1;
    S2 o = id2();
    if (j < k.nseg) {
        int prev = e.th >= 0 ? (int)CC(e.th) : f0 < k.n ? max((int)CC(f0) - 1, 0) : 0;
        Ent en = {0, 0, 0, e.y, e.vb, e.tl, e.th, prev, 0};
        k.ent[j] = en;
        bool row = e.y >= 0 && TY(e.y) == 0 && CC(e.y) < (u32)k.H;
        bool b2 = false, b3 = false;
        i64 a = max(j * k.seg, f0), b = min(j * k.seg + k.seg, k.n);
        for (i64 i = a; i < b; ++i) {
            u32 t = TY(i);
            if (t <= 1) row = t == 0 && CC(i) < (u32)k.H;
            else if (t == 3) { o.reset = 1; o.g = 0; }
            else if (t == 4) { if (i + 2 < k.n && TY(i + 1) == 4 && TY(i + 2) == 5 && row) ++o.g; }
            else if (t == 8) {
                int hv = (int)CC(i);
                bool wr = prev >= hv + 2048;
                b2 |= hv < prev && !wr;
                b3 |= hv != prev && (wr ? hv + 4096 - prev : hv - prev) > 2048;
                o.wraps += wr;
                if (hv != prev) o.ct = i;
                prev = hv;
            }
        }
        s2[j] = o;
        if (b2) bad = 1;
        if (b3) atomicOr(&k.info->flags, 16);
    }
    S2 r = bscan(o, sh2, OpS2());
    if (threadIdx.x == TB - 1) agg[blockIdx.x] = r;
    if (threadIdx.x == 0 && bad) atomicOr(&k.info->flags, 8);
}

extern "C" __global__ void k_s2(const S2 *agg, S2 *pre, i64 nb) {
    __shared__ S2 sh[TB];
    scan_one(agg, pre, nb, id2(), OpS2(), sh);
}

extern "C" __global__ void k_stats(Ctx k, const S2 *s2, const S2 *pre2, S3 *agg) {
    __shared__ S2 sh2[TB];
    __shared__ S3 sh3[TB];
    __shared__ int bf;
    i64 j = (i64)blockIdx.x * TB + threadIdx.x;
    if (threadIdx.x == 0) bf = 0;
    i64 f0 = 0;
    Ent e = evt3_none();
    if (k.fmt == 0) {
        f0 = k.info->f0;
        S2 v = j < k.nseg ? s2[j] : id2();
        bscan(v, sh2, OpS2());
        S2 x = OpS2()(pre2[blockIdx.x], threadIdx.x ? sh2[threadIdx.x - 1] : id2());
        if (j < k.nseg) {
            e = k.ent[j];
            evt3_resolve(k.w, k.n, f0, e, x.wraps, x.ct, x.reset, x.g);
            k.ent[j] = e;
        }
    }
    i64 cnt = 0, ft = IMAX, lt = 0, mx = IMIN;
    int fl = 0;
    if (j < k.nseg) {
        int Wf = k.Wo * abs(k.f), Hf = k.Ho * abs(k.f);
        evt3_walk(k, e, j, f0, [&](int x, int y, int p, i64 t) {
            if (cnt == 0) ft = t;
            else if (t < lt) fl |= 1;
            lt = t; mx = max(mx, t); ++cnt;
            if (x >= Wf || y >= Hf) fl |= 2;
        });
        k.ft[j] = ft;
        k.mt[j] = mx;
    }
    S3 v3 = {mx, cnt, ft};
    S3 r = bscan(v3, sh3, OpS3());
    S3 ex = threadIdx.x ? sh3[threadIdx.x - 1] : id3();
    if (ex.mx > ft) fl |= 4;
    if (fl) atomicOr(&bf, fl);
    __syncthreads();
    if (threadIdx.x == TB - 1) agg[blockIdx.x] = r;
    if (threadIdx.x == 0 && bf) atomicOr(&k.info->flags, bf);
}

extern "C" __global__ void k_s3(const S3 *agg, S3 *pre, i64 nb, Info *info) {
    __shared__ S3 sh[TB];
    __shared__ int bf;
    if (threadIdx.x == 0) bf = 0;
    OpS3 op;
    i64 k = (nb + TB - 1) / TB, a = min(nb, (i64)threadIdx.x * k), b = min(nb, a + k);
    S3 s = id3();
    for (i64 i = a; i < b; ++i) s = op(s, agg[i]);
    bscan(s, sh, op);
    S3 r = threadIdx.x ? sh[threadIdx.x - 1] : id3();
    int fl = 0;
    for (i64 i = a; i < b; ++i) {
        S3 x = agg[i];
        pre[i] = r;
        if (r.mx > x.ft) fl = 4;
        r = op(r, x);
    }
    if (fl) atomicOr(&bf, fl);
    __syncthreads();
    if (threadIdx.x == 0) {
        info->tmax = sh[TB - 1].mx;
        info->events = sh[TB - 1].ev;
        if (bf) info->flags |= bf;
    }
}

__device__ __forceinline__ void amin(i64 *p, i64 v) { atomicMin(p, v); }
__device__ __forceinline__ void amax(i64 *p, i64 v) { atomicMax(p, v); }

struct ActiveWindows {
    i64 first = 0, stop = 0, next = IMIN;

    __device__ __forceinline__ bool advance(const Ctx &k, i64 t) {
        if (t < next) return false;
        if (next == IMIN) {
            i64 a = 0, b = k.nends;
            while (a < b) {
                i64 m = (a + b) >> 1;
                if (k.ends[m] < t) a = m + 1;
                else b = m;
            }
            first = stop = a;
        }
        while (first < k.nends && k.ends[first] < t) ++first;
        stop = max(stop, first);
        while (stop < k.nends && k.ends[stop] - k.L <= t) ++stop;
        next = min(first < k.nends ? k.ends[first] + 1 : IMAX,
                   stop < k.nends ? k.ends[stop] - k.L : IMAX);
        return true;
    }
};

__device__ __forceinline__ void schedule_bounds(ActiveWindows windows, i64 lo, i64 hi, i64 *mins, i64 *maxs) {
    for (i64 w = windows.first; w < windows.stop; ++w) {
        amin(mins + w, lo);
        amax(maxs + w, hi);
    }
}

__device__ __forceinline__ i64 window_lo(const Ctx &k, i64 w) {
    return k.ends ? k.ends[w] - k.L : w * k.L - k.closed;
}

__device__ __forceinline__ i64 window_stop(const Ctx &k, i64 w) {
    return k.ends ? k.ends[w] + 1 : w * k.L + k.L;
}

extern "C" __global__ void k_bounds(Ctx k, const S3 *pre3, i64 *lo, i64 *hi) {
    __shared__ i64 sh[TB];
    i64 j = (i64)blockIdx.x * TB + threadIdx.x;
    i64 m = j < k.nseg ? k.mt[j] : IMIN;
    bscan(m, sh, OpMax());
    i64 te = max(pre3[blockIdx.x].mx, threadIdx.x ? sh[threadIdx.x - 1] : IMIN);
    if (j >= k.nseg) return;
    k.te[j] = te;
    i64 w0 = IMAX, w1 = -1;
    if (k.ft[j] != IMAX) {
        i64 rm = k.closed ? te : IMIN;
        if (k.ends) {
            ActiveWindows active;
            i64 first_t = IMAX, last_t = IMIN;
            evt3_segment(k, j, [&](int, int, int, i64 t) {
                rm = max(rm, t);
                t = rm;
                ActiveWindows previous = active;
                if (active.advance(k, t)) {
                    schedule_bounds(previous, first_t, last_t, lo, hi);
                    first_t = t;
                }
                last_t = t;
                if (active.first < active.stop) {
                    w0 = min(w0, active.first);
                    w1 = max(w1, active.stop - 1);
                }
            });
            schedule_bounds(active, first_t, last_t, lo, hi);
            k.wmin[j] = w0;
            k.wmax[j] = w1;
            return;
        }
        i64 cw = -1, cl = 0, ch = 0;
        i64 L = k.L;
        int closed = k.closed;
        i64 nxb = IMIN, ws = 0, ww = 0;
        evt3_segment(k, j, [&](int, int, int, i64 t) {
            if (closed) { rm = max(rm, t); t = rm; }
            i64 tt = closed ? t + 1 : t;
            if (tt < 0 || tt >= nxb) { ww = tt / L; ws = ww * L; nxb = tt < 0 ? IMIN : ws + L; }
            if (ww != cw) {
                if (cw >= 0) { amin(lo + cw, cl); amax(hi + cw, ch); }
                cw = ww; cl = t; ch = t;
            } else { cl = min(cl, t); ch = max(ch, t); }
            w0 = min(w0, ww); w1 = max(w1, ww);
            if (closed && tt == ws && ww >= 1) {
                amin(lo + ww - 1, t); amax(hi + ww - 1, t);
                w0 = min(w0, ww - 1);
            }
        });
        if (cw >= 0) { amin(lo + cw, cl); amax(hi + cw, ch); }
    }
    k.wmin[j] = w0;
    k.wmax[j] = w1;
}

__device__ __forceinline__ void bump(unsigned char *out, i64 cell, u32 cutoff, int closed) {
    u32 *wp = (u32 *)(out + (cell & ~(i64)3));
    u32 sh = (u32)(cell & 3) * 8;
    u32 old = *(volatile u32 *)wp;
    while (true) {
        u32 b = (old >> sh) & 0xFFu;
        if (!closed && b >= cutoff) return;
        u32 nw = (old & ~(0xFFu << sh)) | (((b + 1) & 0xFFu) << sh);
        u32 prev = atomicCAS(wp, old, nw);
        if (prev == old) return;
        old = prev;
    }
}

extern "C" __global__ void k_fill(Ctx k, const i64 *lo, const i64 *hi, i64 j0, i64 nb, int bins, int cutoff, unsigned char *out) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg || k.wmax[j] < j0 || k.wmin[j] >= j0 + nb) return;
    i64 rm = k.closed ? k.te[j] : IMIN;
    i64 L = k.L;
    int closed = k.closed, f = abs(k.f), nn = k.f < 0, hf = f >> 1, W = k.Wo;
    i64 P = (i64)k.Ho * W, C = 2 * (i64)bins * P;
    ActiveWindows active;
    evt3_segment(k, j, [&](int x, int y, int p, i64 t) {
        if (closed) { rm = max(rm, t); t = rm; }
        if (nn && (x % f != hf || y % f != hf)) return;
        i64 pix = (i64)(p > 0) * bins * P + (i64)(y / f) * W + (x / f);
        if (k.ends) {
            active.advance(k, t);
            for (i64 w = max(active.first, j0); w < min(active.stop, j0 + nb); ++w) {
                i64 span = max(hi[w] - lo[w], (i64)1);
                i64 bin = min((t - lo[w]) * bins / span, (i64)(bins - 1));
                bump(out, (w - j0) * C + bin * P + pix, (u32)cutoff, closed);
            }
            return;
        }
        i64 ww = (closed ? t + 1 : t) / L;
        if (ww >= j0 && ww < j0 + nb) {
            i64 l = lo[ww], s = max(hi[ww] - l, (i64)1);
            i64 bb = min((t - l) * bins / s, (i64)(bins - 1));
            bump(out, (ww - j0) * C + bb * P + pix, (u32)cutoff, closed);
        }
        if (closed && (t + 1) % L == 0 && ww >= 1 && ww - 1 >= j0 && ww - 1 < j0 + nb) {
            i64 w2 = ww - 1, l = lo[w2], s = max(hi[w2] - l, (i64)1);
            i64 bb = min((t - l) * bins / s, (i64)(bins - 1));
            bump(out, (w2 - j0) * C + bb * P + pix, (u32)cutoff, closed);
        }
    });
}

extern "C" __global__ void k_clamp(unsigned char *out, i64 m, int cutoff) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 16 >= m) return;
    if (i * 16 + 16 > m || ((unsigned long long)out & 15)) {
        for (i64 z = i * 16; z < min(m, i * 16 + 16); ++z) out[z] = (unsigned char)min((int)out[z], cutoff);
        return;
    }
    uint4 *q = (uint4 *)out + i;
    uint4 v = *q;
    u32 c = (u32)cutoff * 0x01010101u;
    v.x = __vminu4(v.x, c); v.y = __vminu4(v.y, c); v.z = __vminu4(v.z, c); v.w = __vminu4(v.w, c);
    *q = v;
}

#define K7S 16
#define K7Q 32
#define K7HTB 11
#define K7HT (1 << K7HTB)
#define K7HCW (2 * K7HT)

struct K7 {
    Ctx c;
    const i64 *lo, *hi, *bseg;
    const uint2 *ss;
    i64 windows, f0;
    int bins, cutoff, ok, pad;
};

struct St7 { i64 loops, base, low, lth; int prev, g; bool row, hasvb; u32 yv, vbc; };

struct Dk { const u16 *__restrict__ w; const Ent *ent; const uint2 *ss; i64 n, seg; int H, W; };

template <class K>
__device__ __forceinline__ St7 st7_entry(const K &k, const Ent &e) {
    const u16 *__restrict__ w = k.w;
    St7 s;
    s.loops = e.loops; s.base = e.base; s.low = e.low; s.lth = -1; s.prev = e.hv; s.g = e.g;
    s.row = e.y >= 0 && TY(e.y) == 0 && CC(e.y) < (u32)k.H;
    s.yv = e.y >= 0 ? CC(e.y) : 0;
    s.hasvb = e.vb >= 0;
    s.vbc = s.hasvb ? CC(e.vb) : 0;
    return s;
}

template <class K, class F>
__device__ __forceinline__ void run7(const K &k, St7 &s, i64 a, i64 b, i64 shift, F &&emit) {
    VW w(k.w, k.n);
    for (i64 i = a; i < b; ++i) {
        u32 t = TY(i), c = CC(i);
        switch (t) {
        case 0: case 1:
            s.row = t == 0 && c < (u32)k.H; s.yv = c; break;
        case 2:
            if (s.row) emit((int)(c & 0x7FF), (int)s.yv, (int)((c >> 11) & 1), s.base + s.low);
            break;
        case 3:
            s.hasvb = true; s.vbc = c; s.g = 0; break;
        case 4:
            if (i + 2 < k.n && TY(i + 1) == 4 && TY(i + 2) == 5 && s.row) {
                int bx = (int)(s.vbc & 0x7FF) + 32 * s.g;
                ++s.g;
                if (s.hasvb && bx + 32 <= k.W) {
                    u32 m = c | (CC(i + 1) << 12) | ((CC(i + 2) & 0xFF) << 24);
                    int p = (int)((s.vbc >> 11) & 1);
                    i64 tt = s.base + s.low;
                    while (m) {
                        int bit = __ffs(m) - 1;
                        m &= m - 1;
                        emit(bx + bit, (int)s.yv, p, tt);
                    }
                }
            }
            break;
        case 6:
            s.low = c; break;
        case 8: {
            int hv = (int)c;
            if (s.prev >= hv + 2048) ++s.loops;
            if (hv != s.prev) s.low = 0;
            s.prev = hv;
            s.base = ((s.loops << 24) | ((i64)hv << 12)) - shift;
            s.lth = i;
            break;
        }
        default: break;
        }
    }
}

extern "C" __global__ void k7_sub(Ctx k, uint2 *ss, int *bad) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg) return;
    const u16 *w = k.w;
    i64 f0 = k.info->f0;
    if (f0 >= k.n) return;
    i64 s0 = j * k.seg, a = max(s0, f0), b = min(s0 + k.seg, k.n);
    i64 shift = (i64)max((int)CC(f0) - 1, 0) << 12;
    Ent e = k.ent[j];
    St7 s = st7_entry(k, e);
    int fl = 0;
    i64 cur = a;
    for (int q = 1; q < K7Q; ++q) {
        i64 stop = min(s0 + (i64)q * K7S, b);
        if (cur < stop) {
            run7(k, s, cur, stop, shift, [](int, int, int, i64) {});
            cur = stop;
        }
        i64 wd = s.loops - e.loops;
        u32 tho = s.lth >= 0 ? (u32)(s.lth - s0) : 0x3FFu;
        if (wd < 0 || wd > 3 || s.g < 0 || s.g > 1023 || s.low < 0 || s.low > 4095) fl = 1;
        uint2 v;
        v.x = (u32)s.low | (s.yv << 12) | ((u32)s.row << 24) | ((u32)s.hasvb << 25) | ((u32)wd << 26);
        v.y = s.vbc | (tho << 12) | ((u32)s.g << 22);
        ss[j * (K7Q - 1) + q - 1] = v;
    }
    if (fl) atomicOr(bad, 1);
}

extern "C" __global__ void k7_stats(Ctx k, const S2 *s2, const S2 *pre2, S3 *agg, uint2 *ss, int *bad) {
    __shared__ S2 sh2[TB];
    __shared__ S3 sh3[TB];
    __shared__ int bf;
    i64 j = (i64)blockIdx.x * TB + threadIdx.x;
    if (threadIdx.x == 0) bf = 0;
    const u16 *w = k.w;
    i64 f0 = k.info->f0;
    Ent e = {0, 0, 0, -1, -1, -1, -1, 0, 0};
    S2 v = j < k.nseg ? s2[j] : id2();
    bscan(v, sh2, OpS2());
    S2 x = OpS2()(pre2[blockIdx.x], threadIdx.x ? sh2[threadIdx.x - 1] : id2());
    i64 shift = f0 < k.n ? (i64)max((int)CC(f0) - 1, 0) << 12 : 0;
    if (j < k.nseg) {
        e = k.ent[j];
        e.loops = x.wraps;
        e.base = e.th >= 0 ? ((x.wraps << 24) | ((i64)CC(e.th) << 12)) - shift : 0;
        e.low = e.tl >= 0 && e.tl > x.ct ? (i64)CC(e.tl) : 0;
        e.g = x.reset ? (int)x.g : 0;
        k.ent[j] = e;
    }
    i64 cnt = 0, ft = IMAX, lt = 0, mx = IMIN;
    int fl = 0, sb = 0;
    if (j < k.nseg) {
        int Wf = k.Wo * abs(k.f), Hf = k.Ho * abs(k.f);
        auto st = [&](int xx, int yy, int, i64 t) {
            if (cnt == 0) ft = t;
            else if (t < lt) fl |= 1;
            lt = t; mx = max(mx, t); ++cnt;
            if (xx >= Wf || yy >= Hf) fl |= 2;
        };
        if (f0 < k.n) {
            i64 s0 = j * k.seg, a = max(s0, f0), b = min(s0 + k.seg, k.n);
            St7 s = st7_entry(k, e);
            i64 cur = a;
            for (int q = 1; q < K7Q; ++q) {
                i64 stop = min(s0 + (i64)q * K7S, b);
                if (cur < stop) {
                    run7(k, s, cur, stop, shift, st);
                    cur = stop;
                }
                i64 wd = s.loops - e.loops;
                u32 tho = s.lth >= 0 ? (u32)(s.lth - s0) : 0x3FFu;
                if (wd < 0 || wd > 3 || s.g < 0 || s.g > 1023 || s.low < 0 || s.low > 4095) sb = 1;
                uint2 o;
                o.x = (u32)s.low | (s.yv << 12) | ((u32)s.row << 24) | ((u32)s.hasvb << 25) | ((u32)wd << 26);
                o.y = s.vbc | (tho << 12) | ((u32)s.g << 22);
                ss[j * (K7Q - 1) + q - 1] = o;
            }
            if (cur < b) run7(k, s, cur, b, shift, st);
        }
        k.ft[j] = ft;
        k.mt[j] = mx;
    }
    S3 v3 = {mx, cnt, ft};
    S3 r = bscan(v3, sh3, OpS3());
    S3 ex = threadIdx.x ? sh3[threadIdx.x - 1] : id3();
    if (ex.mx > ft) fl |= 4;
    if (fl) atomicOr(&bf, fl);
    __syncthreads();
    if (threadIdx.x == TB - 1) agg[blockIdx.x] = r;
    if (threadIdx.x == 0 && bf) atomicOr(&k.info->flags, bf);
    if (sb) atomicOr(bad, 1);
}

__device__ __forceinline__ St7 st7_load(const Dk &k, i64 j, int q, i64 shift) {
    const u16 *__restrict__ w = k.w;
    const Ent *ep = k.ent + j;
    if (q == 0) return st7_entry(k, *ep);
    uint2 v = k.ss[j * (K7Q - 1) + q - 1];
    St7 s;
    s.low = v.x & 0xFFFu; s.yv = (v.x >> 12) & 0xFFFu; s.row = (v.x >> 24) & 1u; s.hasvb = (v.x >> 25) & 1u;
    s.vbc = v.y & 0xFFFu; s.g = (int)(v.y >> 22); s.lth = -1;
    u32 tho = (v.y >> 12) & 0x3FFu;
    s.loops = ep->loops + (i64)((v.x >> 26) & 3u);
    if (tho == 0x3FFu) { s.base = ep->base; s.prev = ep->hv; }
    else {
        int hv = (int)CC(j * k.seg + tho);
        s.prev = hv;
        s.base = ((s.loops << 24) | ((i64)hv << 12)) - shift;
    }
    return s;
}

__device__ __forceinline__ void k7_tb(const Ctx &k, i64 gw, int b, int bins, i64 l, i64 s, i64 &tlo, i64 &thi) {
    i64 wlo = window_lo(k, gw), whi = window_stop(k, gw);
    tlo = max(wlo, l + ((i64)b * s + bins - 1) / bins);
    thi = b < bins - 1 ? min(whi, l + ((i64)(b + 1) * s + bins - 1) / bins) : whi;
}

__device__ __forceinline__ i64 k7_first_ge(const Ctx &k, i64 v) {
    i64 a = 0, z = k.nseg;
    while (a < z) { i64 m = (a + z) >> 1; if (max(k.te[m], k.mt[m]) >= v) z = m; else a = m + 1; }
    return a;
}

__device__ __forceinline__ i64 k7_last_lt(const Ctx &k, i64 v) {
    i64 a = 0, z = k.nseg;
    while (a < z) { i64 m = (a + z) >> 1; if (k.te[m] >= v) z = m; else a = m + 1; }
    return a - 1;
}

extern "C" __global__ void k7_bseg(Ctx k, const i64 *lo, const i64 *hi, i64 nw, int bins, i64 *bs) {
    i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nw * bins) return;
    i64 gw = q / bins;
    int b = (int)(q % bins);
    i64 l = lo[gw], h = hi[gw], j0 = 1, j1 = 0;
    if (h >= l) {
        i64 tlo, thi;
        k7_tb(k, gw, b, bins, l, max(h - l, (i64)1), tlo, thi);
        if (tlo < thi) { j0 = k7_first_ge(k, tlo); j1 = k7_last_lt(k, thi); }
    }
    bs[2 * q] = j0;
    bs[2 * q + 1] = j1;
}

extern "C" __global__ void __launch_bounds__(1024) k7_plane(const K7 *fs, const int *fidx, const i64 *widx, i64 first, i64 s0, unsigned char *out, int *flag, int *list, unsigned long long *tot) {
    extern __shared__ u32 sh[];
    __shared__ int fl;
    i64 slot = s0 + blockIdx.y;
    const K7 &F = fs[fidx ? fidx[slot] : 0];
    const Dk k = {F.c.w, F.c.ent, F.ss, F.c.n, (i64)F.c.seg, F.c.H, F.c.W};
    int bins = F.bins, b = blockIdx.x % bins, W = F.c.Wo, f = abs(F.c.f), nn = F.c.f < 0, hf = f >> 1, closed = F.c.closed;
    int rb = F.pad > 0 ? F.pad : F.c.Ho, r0 = (int)(blockIdx.x / bins) * rb;
    if (r0 >= F.c.Ho) return;
    int nr = min(rb, F.c.Ho - r0);
    int fsh = (f & (f - 1)) == 0 ? __ffs(f) - 1 : -1;
    i64 f0 = F.f0;
    const i64 *bsg = F.bseg, *wlo = F.lo, *whi = F.hi;
    int P = nr * W;
    int nwd = (2 * P) >> 3;
    u32 *hk = sh + nwd, *hv = hk + K7HT;
    int nz = nwd + (closed ? K7HCW : 0);
    for (int i = threadIdx.x; i < nz; i += blockDim.x) sh[i] = i >= nwd && i < nwd + K7HT ? 0xFFFFFFFFu : 0u;
    if (threadIdx.x == 0) fl = 0;
    __syncthreads();
    i64 gw = widx ? widx[slot] : first + slot;
    i64 q0 = gw * bins + b;
    i64 j0 = bsg[2 * q0], j1 = bsg[2 * q0 + 1];
    u32 cutoff = (u32)F.cutoff;
    if (j0 <= j1) {
        const u16 *__restrict__ w = k.w;
        i64 l = wlo[gw], s = max(whi[gw] - l, (i64)1), tlo, thi;
        k7_tb(F.c, gw, b, bins, l, s, tlo, thi);
        i64 shift = (i64)max((int)CC(f0) - 1, 0) << 12;
        i64 nit = (j1 - j0 + 1) * K7Q;
        for (i64 it = threadIdx.x; it < nit; it += blockDim.x) {
            i64 j = j0 + it / K7Q;
            int q = (int)(it % K7Q);
            i64 sb = j * k.seg;
            i64 i0 = max(sb + (i64)q * K7S, f0), i1 = min(sb + (i64)(q + 1) * K7S, k.n);
            if (i0 >= i1) continue;
            St7 st = st7_load(k, j, q, shift);
            run7(k, st, i0, i1, shift, [&](int x, int y, int p, i64 t) {
                if (t < tlo || t >= thi) return;
                if (nn && (x % f != hf || y % f != hf)) return;
                int yy = (fsh >= 0 ? y >> fsh : y / f) - r0;
                if ((unsigned)yy >= (unsigned)nr) return;
                u32 c = (u32)((p > 0) * P + yy * W + (fsh >= 0 ? x >> fsh : x / f));
                u32 sf = (c & 7u) * 4u;
                u32 *a = &sh[c >> 3];
                u32 o = *(volatile u32 *)a;
                while (true) {
                    if (((o >> sf) & 15u) >= cutoff) {
                        if (closed) {
                            u32 h = (c * 2654435761u) >> (32 - K7HTB);
                            bool ok = false;
                            for (int pr = 0; pr < 32 && !ok; ++pr) {
                                u32 kk = hk[h];
                                if (kk == 0xFFFFFFFFu) kk = atomicCAS(&hk[h], 0xFFFFFFFFu, c);
                                if (kk == 0xFFFFFFFFu || kk == c) { atomicAdd(&hv[h], 1u); ok = true; }
                                h = (h + 1) & (K7HT - 1);
                            }
                            if (!ok) fl = 1;
                        }
                        break;
                    }
                    u32 r = atomicCAS(a, o, o + (1u << sf));
                    if (r == o) break;
                    o = r;
                }
            });
        }
    }
    __syncthreads();
    if (closed) {
        for (int e = threadIdx.x; e < K7HT; e += blockDim.x) {
            u32 kk = hk[e];
            if (kk == 0xFFFFFFFFu) continue;
            u32 m = (cutoff + hv[e]) & 255u;
            if (m < cutoff) {
                u32 sf = (kk & 7u) * 4u;
                atomicAnd(&sh[kk >> 3], ~(15u << sf));
                atomicOr(&sh[kk >> 3], m << sf);
            }
        }
        __syncthreads();
    }
    i64 Pf = (i64)F.c.Ho * W, C = 2 * (i64)bins * Pf;
    unsigned char *o = out + slot * C + (i64)r0 * W;
    int ng = (2 * P) >> 4;
    for (int i = threadIdx.x; i < ng; i += blockDim.x) {
        u32 w0 = sh[2 * i], w1 = sh[2 * i + 1];
        int c0 = i << 4;
        int pp = c0 >= P;
        int pix = c0 - pp * P;
        u32 a0 = w0 & 0x0F0F0F0Fu, b0 = (w0 >> 4) & 0x0F0F0F0Fu;
        u32 a1 = w1 & 0x0F0F0F0Fu, b1 = (w1 >> 4) & 0x0F0F0F0Fu;
        uint4 v;
        v.x = __byte_perm(a0, b0, 0x5140); v.y = __byte_perm(a0, b0, 0x7362);
        v.z = __byte_perm(a1, b1, 0x5140); v.w = __byte_perm(a1, b1, 0x7362);
        *(uint4 *)(o + ((i64)pp * bins + b) * Pf + pix) = v;
    }
    if (threadIdx.x == 0 && fl && atomicExch(flag + slot, 1) == 0) {
        list[1 + atomicAdd(list, 1)] = (int)slot;
        atomicAdd(tot, 1ull);
    }
}

extern "C" __global__ void k7_zero(const K7 *fs, const int *fidx, unsigned char *out, const int *list) {
    for (int e = blockIdx.y; e < list[0]; e += gridDim.y) {
    i64 slot = list[1 + e];
    const K7 &F = fs[fidx ? fidx[slot] : 0];
    i64 C = 2 * (i64)F.bins * F.c.Ho * F.c.Wo;
    uint4 *o = (uint4 *)(out + slot * C);
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < C / 16; i += (i64)gridDim.x * blockDim.x) o[i] = make_uint4(0u, 0u, 0u, 0u);
    }
}

extern "C" __global__ void k7_refill(const K7 *fs, const int *fidx, const i64 *widx, i64 first, unsigned char *out, const int *list) {
    __shared__ i64 rg[2];
    for (int e = blockIdx.y; e < list[0]; e += gridDim.y) {
    i64 slot = list[1 + e];
    const K7 &F = fs[fidx ? fidx[slot] : 0];
    const Ctx &k = F.c;
    i64 gw = widx ? widx[slot] : first + slot;
    i64 start = window_lo(k, gw), stop = window_stop(k, gw);
    if (threadIdx.x == 0) {
        rg[0] = k7_first_ge(k, start);
        rg[1] = k7_last_lt(k, stop);
    }
    __syncthreads();
    int bins = F.bins, closed = k.closed, f = abs(k.f), nn = k.f < 0, hf = f >> 1, W = k.Wo;
    i64 P = (i64)k.Ho * W, C = 2 * (i64)bins * P;
    unsigned char *o = out + slot * C;
    i64 l = F.lo[gw], s = max(F.hi[gw] - l, (i64)1);
    u32 cutoff = (u32)F.cutoff;
    for (i64 j = rg[0] + (i64)blockIdx.x * blockDim.x + threadIdx.x; j <= rg[1]; j += (i64)gridDim.x * blockDim.x) {
        Ent e = k.ent[j];
        evt3_walk(k, e, j, F.f0, [&](int x, int y, int p, i64 t) {
            if (nn && (x % f != hf || y % f != hf)) return;
            if (t < start || t >= stop) return;
            i64 pix = (i64)(p > 0) * bins * P + (i64)(y / f) * W + (x / f);
            i64 bb = min((t - l) * bins / s, (i64)(bins - 1));
            bump(o, bb * P + pix, cutoff, closed);
        });
    }
    __syncthreads();
    }
}

extern "C" __global__ void k7_clamp(const K7 *fs, const int *fidx, unsigned char *out, const int *list) {
    for (int e = blockIdx.y; e < list[0]; e += gridDim.y) {
    i64 slot = list[1 + e];
    const K7 &F = fs[fidx ? fidx[slot] : 0];
    if (!F.c.closed) continue;
    i64 C = 2 * (i64)F.bins * F.c.Ho * F.c.Wo;
    uint4 *q = (uint4 *)(out + slot * C);
    u32 c = (u32)F.cutoff * 0x01010101u;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < C / 16; i += (i64)gridDim.x * blockDim.x) {
        uint4 v = q[i];
        v.x = __vminu4(v.x, c); v.y = __vminu4(v.y, c); v.z = __vminu4(v.z, c); v.w = __vminu4(v.w, c);
        q[i] = v;
    }
    }
}

template <class F>
__device__ __forceinline__ void lvisit(const Ctx &k, i64 j, const i64 *lo, const i64 *hi, i64 j0, i64 nb, int bins, int K, float r, F &&fn) {
    i64 f0 = k.fmt == 1 ? 0 : k.info->f0;
    Ent e = {0, 0, 0, -1, -1, -1, -1, 0, 0};
    if (k.fmt == 0) e = k.ent[j];
    i64 rm = k.closed ? k.te[j] : IMIN;
    i64 L = k.L;
    int closed = k.closed, f = k.f, W = k.Wo;
    i64 P = (i64)k.Ho * W, C = 2 * (i64)bins * P;
    float sc = (float)(K - 1) / (2.0f * r);
    auto put = [&](i64 w2, i64 t, int p, i64 pix) {
        i64 l = lo[w2], s = max(hi[w2] - l, (i64)1);
        float u = (float)((double)(t - l) * bins / (double)s);
        int b0 = max(0, (int)ceilf(u - 0.5f - r)), b1 = min(bins - 1, (int)floorf(u - 0.5f + r));
        i64 base = (w2 - j0) * C + pix;
        for (int b = b0; b <= b1; ++b) {
            float q = (u - ((float)b + 0.5f) + r) * sc;
            if (q < 0.0f || q > (float)(K - 1)) continue;
            int k0 = min((int)q, K - 2);
            float a = q - (float)k0;
            int c = p * bins + b;
            fn(base + (i64)c * P, c, k0, a);
        }
    };
    evt3_walk(k, e, j, f0, [&](int x, int y, int p, i64 t) {
        if (closed) { rm = max(rm, t); t = rm; }
        i64 ww = (closed ? t + 1 : t) / L;
        int pp = p > 0;
        i64 pix = (i64)(y / f) * W + (x / f);
        if (ww >= j0 && ww < j0 + nb) put(ww, t, pp, pix);
        if (closed && (t + 1) % L == 0 && ww >= 1 && ww - 1 >= j0 && ww - 1 < j0 + nb) put(ww - 1, t, pp, pix);
    });
}

extern "C" __global__ void k_lfill(Ctx k, const i64 *lo, const i64 *hi, i64 j0, i64 nb, int bins, int K, float r, const float *th, float *out) {
    __shared__ float sth[1024];
    int n = 2 * bins * K;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sth[i] = th[i];
    __syncthreads();
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg || k.wmax[j] < j0 || k.wmin[j] >= j0 + nb) return;
    lvisit(k, j, lo, hi, j0, nb, bins, K, r, [&](i64 cell, int c, int k0, float a) {
        float v = sth[c * K + k0] * (1.0f - a) + sth[c * K + k0 + 1] * a;
        if (v != 0.0f) atomicAdd(out + cell, v);
    });
}

extern "C" __global__ void k_lgrad(Ctx k, const i64 *lo, const i64 *hi, i64 j0, i64 nb, int bins, int K, float r, const float *g, double *gth) {
    __shared__ float acc[1024];
    int n = 2 * bins * K;
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc[i] = 0.0f;
    __syncthreads();
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < k.nseg && k.wmax[j] >= j0 && k.wmin[j] < j0 + nb) {
        int key[6] = {-1, -1, -1, -1, -1, -1};
        float s0[6] = {0, 0, 0, 0, 0, 0}, s1[6] = {0, 0, 0, 0, 0, 0};
        lvisit(k, j, lo, hi, j0, nb, bins, K, r, [&](i64 cell, int c, int k0, float a) {
            float gv = g[cell];
            int kk = c * K + k0;
            int sl = (c / bins) * 3 + (c % bins) % 3;
#pragma unroll
            for (int z = 0; z < 6; ++z) {
                if (z == sl) {
                    if (key[z] != kk) {
                        if (key[z] >= 0) { atomicAdd(acc + key[z], s0[z]); atomicAdd(acc + key[z] + 1, s1[z]); }
                        key[z] = kk; s0[z] = 0.0f; s1[z] = 0.0f;
                    }
                    s0[z] += gv * (1.0f - a);
                    s1[z] += gv * a;
                }
            }
        });
#pragma unroll
        for (int z = 0; z < 6; ++z) if (key[z] >= 0) { atomicAdd(acc + key[z], s0[z]); atomicAdd(acc + key[z] + 1, s1[z]); }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (acc[i] != 0.0f) atomicAdd(gth + i, (double)acc[i]);
}

extern "C" __global__ void k_ldump(Ctx k, const i64 *lo, const i64 *hi, i64 j0, i64 nb, int bins, unsigned long long *cnt, i64 cap, i64 *cell, double *u) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg || k.wmax[j] < j0 || k.wmin[j] >= j0 + nb) return;
    i64 f0 = k.fmt == 1 ? 0 : k.info->f0;
    Ent e = {0, 0, 0, -1, -1, -1, -1, 0, 0};
    if (k.fmt == 0) e = k.ent[j];
    i64 rm = k.closed ? k.te[j] : IMIN;
    i64 L = k.L;
    int closed = k.closed, f = k.f, W = k.Wo;
    i64 P = (i64)k.Ho * W, C = 2 * (i64)bins * P;
    auto put = [&](i64 w2, i64 t, int p, i64 pix) {
        i64 l = lo[w2], s = max(hi[w2] - l, (i64)1);
        unsigned long long at = atomicAdd(cnt, 1ULL);
        if ((i64)at < cap) {
            cell[at] = (w2 - j0) * C + (i64)p * bins * P + pix;
            u[at] = (double)(t - l) * bins / (double)s;
        }
    };
    evt3_walk(k, e, j, f0, [&](int x, int y, int p, i64 t) {
        if (closed) { rm = max(rm, t); t = rm; }
        i64 ww = (closed ? t + 1 : t) / L;
        int pp = p > 0;
        i64 pix = (i64)(y / f) * W + (x / f);
        if (ww >= j0 && ww < j0 + nb) put(ww, t, pp, pix);
        if (closed && (t + 1) % L == 0 && ww >= 1 && ww - 1 >= j0 && ww - 1 < j0 + nb) put(ww - 1, t, pp, pix);
    });
}

extern "C" __global__ void k_lsplat(Ctx k, const i64 *lo, const i64 *hi, i64 j0, i64 nb, int bins, int J, float u0, float h, float *out) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg || k.wmax[j] < j0 || k.wmin[j] >= j0 + nb) return;
    i64 f0 = k.fmt == 1 ? 0 : k.info->f0;
    Ent e = {0, 0, 0, -1, -1, -1, -1, 0, 0};
    if (k.fmt == 0) e = k.ent[j];
    i64 rm = k.closed ? k.te[j] : IMIN;
    i64 L = k.L;
    int closed = k.closed, f = k.f, W = k.Wo;
    i64 P = (i64)k.Ho * W, C = 2 * (i64)J * P;
    float ih = 1.0f / h;
    auto put = [&](i64 w2, i64 t, int p, i64 pix) {
        i64 l = lo[w2], s = max(hi[w2] - l, (i64)1);
        float u = (float)((double)(t - l) * bins / (double)s);
        float q = (u - u0) * ih;
        int n0 = (int)floorf(q);
        float a = q - (float)n0;
        i64 base = (w2 - j0) * C + (i64)p * J * P + pix;
        if (n0 >= 0 && n0 < J && a < 1.0f) atomicAdd(out + base + (i64)n0 * P, 1.0f - a);
        if (n0 + 1 >= 0 && n0 + 1 < J && a > 0.0f) atomicAdd(out + base + (i64)(n0 + 1) * P, a);
    };
    evt3_walk(k, e, j, f0, [&](int x, int y, int p, i64 t) {
        if (closed) { rm = max(rm, t); t = rm; }
        i64 ww = (closed ? t + 1 : t) / L;
        int pp = p > 0;
        i64 pix = (i64)(y / f) * W + (x / f);
        if (ww >= j0 && ww < j0 + nb) put(ww, t, pp, pix);
        if (closed && (t + 1) % L == 0 && ww >= 1 && ww - 1 >= j0 && ww - 1 < j0 + nb) put(ww - 1, t, pp, pix);
    });
}
