typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
#define MW 8
#define SH 720
#define SW 1280
#define CLIP 10u
#define BIG 0x7FFFFFFF

struct Carry { i64 loops; int started, hv, low, row, yv, hasvb, vbc, g, pad; };
struct S1 { int th, y, tl, vb; };
struct S2 { int wraps, ct, g, reset; };
struct Wins { i64 lo[MW], s[MW], e[MW]; u64 buf[MW]; u64 fl[MW]; int n, pad; };
struct Job {
    const u16 *w; u64 m, a;
    int n, nv, nseg, seg;
    int emit, bins, H, W;
    int ds2, grp;
    i64 bw;
    const Carry *cin; Carry *cout;
    u64 *cnt; u64 *cnt2; int *info; u64 *stats;
    u32 *q; u32 *qn; u32 *qn2; u32 qcap; int qpad;
};
struct Tiles { u32 *ticket; u32 *f1; u32 *f2; S1 *a1; S1 *i1; int *af; int *inf; S2 *a2; S2 *i2; u32 base, seq; };

#define WD(i) (k.w[(k.a + (u64)(i64)(i)) & k.m])
#define TY(i) ((u32)WD(i) >> 12)
#define CC(i) ((u32)WD(i) & 0xFFFu)

struct OpS1 {
    __device__ S1 operator()(const S1 &a, const S1 &b) const { return {max(a.th, b.th), max(a.y, b.y), max(a.tl, b.tl), max(a.vb, b.vb)}; }
};
struct OpS2 {
    __device__ S2 operator()(const S2 &a, const S2 &b) const { return {a.wraps + b.wraps, max(a.ct, b.ct), b.reset ? b.g : a.g + b.g, a.reset | b.reset}; }
};

__device__ __forceinline__ S1 id1() { return {-1, -1, -1, -1}; }
__device__ __forceinline__ S2 id2() { return {0, -1, 0, 0}; }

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
__device__ __forceinline__ void scan_one(const T *in, T *out, int nb, T id, Op op, T *sh) {
    int k = (nb + TB - 1) / TB, a = min(nb, (int)threadIdx.x * k), b = min(nb, a + k);
    T s = id;
    for (int i = a; i < b; ++i) s = op(s, in[i]);
    bscan(s, sh, op);
    T r = threadIdx.x ? sh[threadIdx.x - 1] : id;
    for (int i = a; i < b; ++i) {
        T x = in[i];
        out[i] = r;
        r = op(r, x);
    }
}

__device__ __forceinline__ void p1_seg(const Job &k, int j, S1 &v, int &f) {
    int a = j * k.seg, b = min(a + k.seg, k.n);
    for (int i = a; i < b; ++i) {
        u32 t = TY(i);
        if (t <= 1) v.y = i;
        else if (t == 6) v.tl = i;
        else if (t == 3) v.vb = i;
        else if (t == 8) { v.th = i; if (f == BIG) f = i; }
    }
}

extern "C" __global__ void k_init(Job k) {
    if (threadIdx.x == 0) k.info[0] = BIG;
    if (threadIdx.x < MW) { k.cnt[threadIdx.x] = 0; k.cnt2[threadIdx.x] = 0; }
    if (threadIdx.x == 0 && k.qn2) *k.qn2 = 0;
}

extern "C" __global__ void k_p1(Job k, S1 *s1, S1 *agg) {
    __shared__ S1 sh[TB];
    __shared__ int fm;
    int j = blockIdx.x * TB + threadIdx.x;
    if (threadIdx.x == 0) fm = BIG;
    S1 v = id1();
    int f = BIG;
    if (j < k.nseg) {
        p1_seg(k, j, v, f);
        s1[j] = v;
    }
    __syncthreads();
    if (f != BIG) atomicMin(&fm, f);
    S1 r = bscan(v, sh, OpS1());
    if (threadIdx.x == TB - 1) agg[blockIdx.x] = r;
    if (threadIdx.x == 0 && fm != BIG) atomicMin(&k.info[0], fm);
}

extern "C" __global__ void k_s1(const S1 *agg, S1 *pre, int nb) {
    __shared__ S1 sh[TB];
    scan_one(agg, pre, nb, id1(), OpS1(), sh);
}

__device__ __forceinline__ bool full_at(const Job &k, int i) {
    return i + 2 < k.nv && TY(i + 1) == 4 && TY(i + 2) == 5;
}

__device__ __forceinline__ S1 entry1(const Job &k, S1 e, int lim) {
    if (e.y < lim) e.y = -1;
    if (e.tl < lim) e.tl = -1;
    if (e.vb < lim) e.vb = -1;
    if (e.th < lim) e.th = -1;
    return e;
}

__device__ __forceinline__ void p2_seg(const Job &k, int j, S1 e, const Carry &c, int f0, int lim, S2 &o, u64 &falls, u64 &part) {
    int prev = e.th >= 0 ? (int)CC(e.th) : c.started ? c.hv : (f0 < k.n ? max((int)CC(f0) - 1, 0) : 0);
    bool row = e.y >= 0 ? (TY(e.y) == 0 && CC(e.y) < SH) : (c.started && c.row);
    int a = max(j * k.seg, lim), b = min(j * k.seg + k.seg, k.n);
    for (int i = a; i < b; ++i) {
        u32 t = TY(i);
        if (t <= 1) row = t == 0 && CC(i) < SH;
        else if (t == 3) { o.reset = 1; o.g = 0; }
        else if (t == 4) {
            if (full_at(k, i)) { if (row) ++o.g; }
            else if (!((i64)k.a + i >= 1 && TY(i - 1) == 4 && i + 1 < k.nv && TY(i + 1) == 5)) ++part;
        } else if (t == 5) {
            if (!((i64)k.a + i >= 2 && TY(i - 1) == 4 && TY(i - 2) == 4)) ++part;
        } else if (t == 8) {
            int hv = (int)CC(i);
            bool wr = prev >= hv + 2048;
            falls += hv < prev && !wr;
            o.wraps += wr;
            if (hv != prev) o.ct = i;
            prev = hv;
        }
    }
}

extern "C" __global__ void k_p2(Job k, const S1 *s1, const S1 *pre1, S2 *s2, S2 *agg) {
    __shared__ S1 sh[TB];
    __shared__ S2 sh2[TB];
    int j = blockIdx.x * TB + threadIdx.x;
    S1 v = j < k.nseg ? s1[j] : id1();
    bscan(v, sh, OpS1());
    S1 e = OpS1()(pre1[blockIdx.x], threadIdx.x ? sh[threadIdx.x - 1] : id1());
    Carry c = *k.cin;
    int f0 = k.info[0];
    int lim = c.started ? 0 : f0;
    e = entry1(k, e, lim);
    S2 o = id2();
    u64 falls = 0, part = 0;
    if (j < k.nseg) {
        p2_seg(k, j, e, c, f0, lim, o, falls, part);
        s2[j] = o;
    }
    S2 r = bscan(o, sh2, OpS2());
    if (threadIdx.x == TB - 1) agg[blockIdx.x] = r;
    if (falls) atomicAdd(&k.stats[0], falls);
    if (part) atomicAdd(&k.stats[1], part);
}

extern "C" __global__ void k_s2(const S2 *agg, S2 *pre, int nb) {
    __shared__ S2 sh[TB];
    scan_one(agg, pre, nb, id2(), OpS2(), sh);
}

__device__ __forceinline__ void fset(float *fo, i64 cell, u32 v) {
    atomicMax((int *)(fo + cell), __float_as_int((float)v));
}

__device__ __forceinline__ u32 bump(unsigned short *out, float *fo, i64 cell) {
    u32 sh = (u32)(cell & 1) * 16;
    u32 old = atomicAdd((u32 *)(out + (cell & ~(i64)1)), 1u << sh);
    u32 o = (old >> sh) & 0xFFFFu;
    if (fo && o < CLIP) fset(fo, cell, o + 1);
    return o;
}

#ifdef ES_INLINE
struct SI { const i64 *wq; u64 cb0, ab0, ab1, out; i64 n; int F, OH, OW, K, S, P, sc, pad; };
__device__ SI g_si;
__device__ u32 g_done;
__device__ unsigned short fix2half(i64 v, int sc);
#endif

__device__ __forceinline__ void enq(const Job &k, const unsigned short *out, int w, int ch, int py, int px) {
    u32 am = __activemask();
    int lane = threadIdx.x & 31, lead = __ffs(am) - 1;
    u32 i0 = 0;
    if (lane == lead) i0 = atomicAdd(k.qn, (u32)__popc(am));
    u32 i = __shfl_sync(am, i0, lead) + (u32)__popc(am & ((1u << lane) - 1u));
    if (i < k.qcap) k.q[i] = ((u32)w << 27) | ((u32)ch << 20) | ((u32)py << 10) | (u32)px;
}

__device__ __forceinline__ void put(const Job &k, unsigned short *out, float *fo, int w, i64 tb, int x, int y, int p) {
    int px, py;
    if (k.ds2) {
        if (!(x & 1) || !(y & 1)) return;
        px = x >> 1; py = y >> 1;
    } else {
        px = x >> 2; py = y >> 2;
    }
    if (px >= k.W || py >= k.H) return;
    u32 o = bump(out, fo, (((i64)p * k.bins + tb) * k.H + py) * k.W + px);
    if (k.q && o < CLIP) enq(k, out, w, p * k.bins + (int)tb, py, px);
}

__device__ __forceinline__ void put_vec(const Job &k, unsigned short *out, float *fo, int w, i64 tb, int bx, int y, int p, u32 m) {
    if (!(y & 1)) return;
    u32 sel = m & ((bx & 1) ? 0x55555555u : 0xAAAAAAAAu);
    int py = y >> 1;
    if (!sel || py >= k.H) return;
    i64 c0 = (((i64)p * k.bins + tb) * k.H + py) * k.W + (bx >> 1);
    i64 g0 = c0 & ~(i64)3;
    unsigned long long acc[5] = {0, 0, 0, 0, 0};
    while (sel) {
        int bit = __ffs(sel) - 1;
        sel &= sel - 1;
        if ((bx >> 1) + (bit >> 1) >= k.W) continue;
        i64 c = c0 + (bit >> 1);
        acc[(int)((c - g0) >> 2)] += 1ull << (16 * (int)(c & 3));
    }
    for (int gi = 0; gi < 5; ++gi) {
        if (!acc[gi]) continue;
        unsigned long long old = atomicAdd((unsigned long long *)(out + g0 + 4 * gi), acc[gi]);
        if (!fo && !k.q) continue;
        for (int l = 0; l < 4; ++l) {
            u32 a = (u32)(acc[gi] >> (16 * l)) & 0xFFFFu;
            if (!a) continue;
            u32 o = (u32)(old >> (16 * l)) & 0xFFFFu;
            if (o >= CLIP) continue;
            if (fo) fset(fo, g0 + 4 * gi + l, min(o + a, CLIP));
            if (k.q) {
                int px = (bx >> 1) + (int)(g0 + 4 * gi + l - c0);
                for (u32 r = min(a, CLIP - o); r; --r) enq(k, out, w, p * k.bins + (int)tb, py, px);
            }
        }
    }
}

__device__ __forceinline__ void fill_seg(const Job &k, const Wins &ws, int j, S1 e, S2 q, const Carry &c, bool st, int f0, int lim) {
    i64 loops = (st ? c.loops : 0) + q.wraps;
    int hv = e.th >= 0 ? (int)CC(e.th) : st ? c.hv : 0;
    int low = (e.tl >= 0 && e.tl > q.ct) ? (int)CC(e.tl) : q.ct >= 0 ? 0 : st ? c.low : 0;
    int g = q.reset ? q.g : (st ? c.g : 0) + q.g;
    bool hasvb = e.vb >= 0 ? true : st && c.hasvb;
    u32 vbc = e.vb >= 0 ? CC(e.vb) : (u32)c.vbc;
    bool row;
    u32 yv;
    if (e.y >= 0) { row = TY(e.y) == 0 && CC(e.y) < SH; yv = CC(e.y); }
    else { row = st && c.row; yv = (u32)c.yv; }
    u64 lc[MW];
    for (int w = 0; w < MW; ++w) lc[w] = 0;
    int a = max(j * k.seg, lim), b = min(j * k.seg + k.seg, k.n);
    i64 base = (loops << 24) | ((i64)hv << 12);
    for (int i = a; i < b; ++i) {
        u32 t = TY(i), cc = CC(i);
        u32 m = 0;
        int bx = 0, p = 0;
        if (t <= 1) { row = t == 0 && cc < SH; yv = cc; continue; }
        else if (t == 2) { if (!row) continue; m = 1; bx = (int)(cc & 0x7FF); p = (int)((cc >> 11) & 1); }
        else if (t == 3) { hasvb = true; vbc = cc; g = 0; continue; }
        else if (t == 4) {
            if (!(full_at(k, i) && row)) continue;
            bx = (int)(vbc & 0x7FF) + 32 * g;
            ++g;
            if (!hasvb || bx + 32 > SW) continue;
            m = cc | (CC(i + 1) << 12) | ((CC(i + 2) & 0xFF) << 24);
            p = (int)((vbc >> 11) & 1);
            if (!m) continue;
        }
        else if (t == 6) { low = (int)cc; continue; }
        else if (t == 8) {
            int h = (int)cc;
            if (hv >= h + 2048) ++loops;
            if (h != hv) low = 0;
            hv = h;
            base = (loops << 24) | ((i64)hv << 12);
            continue;
        }
        else continue;
        if (!k.emit || low < 0) continue;
        i64 tt = base + low;
        for (int w = 0; w < ws.n; ++w) {
            if (tt < ws.lo[w] || tt >= ws.e[w]) continue;
            lc[w] += __popc(m);
            if (ws.buf[w] && tt >= ws.s[w]) {
                i64 tb = min((tt - ws.s[w]) / k.bw, (i64)(k.bins - 1));
                unsigned short *out = (unsigned short *)ws.buf[w];
                float *fo = (float *)ws.fl[w];
                if (t == 2) put(k, out, fo, w, tb, bx, (int)yv, p);
                else if (k.grp && k.ds2) put_vec(k, out, fo, w, tb, bx, (int)yv, p, m);
                else while (m) { int bit = __ffs(m) - 1; m &= m - 1; put(k, out, fo, w, tb, bx + bit, (int)yv, p); }
            }
            break;
        }
    }
    for (int w = 0; w < ws.n; ++w) if (lc[w]) atomicAdd(&k.cnt[w], lc[w]);
    if (j == k.nseg - 1) {
        Carry o = c;
        if (st || f0 < k.n) {
            o.loops = loops; o.started = 1; o.hv = hv; o.low = low; o.row = row; o.yv = (int)yv;
            o.hasvb = hasvb; o.vbc = (int)vbc; o.g = g;
        }
        *k.cout = o;
    }
}

extern "C" __global__ void k_fill(Job k, Wins ws, const S1 *s1, const S1 *pre1, const S2 *s2, const S2 *pre2) {
    __shared__ S1 sh[TB];
    __shared__ S2 sh2[TB];
    int j = blockIdx.x * TB + threadIdx.x;
    S1 v1 = j < k.nseg ? s1[j] : id1();
    bscan(v1, sh, OpS1());
    S1 e = OpS1()(pre1[blockIdx.x], threadIdx.x ? sh[threadIdx.x - 1] : id1());
    S2 v2 = j < k.nseg ? s2[j] : id2();
    bscan(v2, sh2, OpS2());
    S2 q = OpS2()(pre2[blockIdx.x], threadIdx.x ? sh2[threadIdx.x - 1] : id2());
    if (j >= k.nseg) return;
    Carry c = *k.cin;
    int f0 = k.info[0];
    bool st = c.started != 0;
    int lim = st ? 0 : f0;
    e = entry1(k, e, lim);
    fill_seg(k, ws, j, e, q, c, st, f0, lim);
}

__device__ __forceinline__ u32 ldf(const u32 *p) { return *(volatile const u32 *)p; }
__device__ __forceinline__ S1 ld1(const S1 *p) { volatile const int *q = (volatile const int *)p; return {q[0], q[1], q[2], q[3]}; }
__device__ __forceinline__ S2 ld2(const S2 *p) { volatile const int *q = (volatile const int *)p; return {q[0], q[1], q[2], q[3]}; }
__device__ __forceinline__ int ldi(const int *p) { return *(volatile const int *)p; }

#ifdef ES_INLINE
__device__ __forceinline__ void bar(u32 t) {
    if (threadIdx.x == 0) while ((int)(ldf(&g_done) - t) < 0) {}
    __syncthreads();
    __threadfence();
}

__device__ __forceinline__ void ipub(const Job &k, const Wins &ws, int pb) {
    u32 np = (u32)ws.pad >> 3;
    bar((u32)k.qpad);
    const SI &s = g_si;
    u32 n = min(ldf(k.qn), k.qcap);
    int lane = threadIdx.x & 31;
    u32 nw = (np * TB) >> 5;
    for (u32 i = ((u32)pb * TB + threadIdx.x) >> 5; i < n; i += nw) {
        u32 r = __ldcg(k.q + i);
        int px = (int)(r & 1023u), py = (int)((r >> 10) & 1023u), ch = (int)((r >> 20) & 127u), w = (int)(r >> 27);
        u64 *acc = (u64 *)(ws.buf[w] == s.cb0 ? s.ab0 : s.ab1);
        for (int oy = (py + s.P) / s.S; oy >= 0; --oy) {
            int ky = py + s.P - s.S * oy;
            if (ky >= s.K) break;
            if (oy >= s.OH) continue;
            for (int ox = (px + s.P) / s.S; ox >= 0; --ox) {
                int kx = px + s.P - s.S * ox;
                if (kx >= s.K) break;
                if (ox >= s.OW) continue;
                const i64 *wp = s.wq + ((i64)(ch * s.K + ky) * s.K + kx) * s.F;
                u64 *d = acc + ((i64)oy * s.OW + ox) * s.F;
                for (int f = lane; f < s.F; f += 32) atomicAdd(d + f, (u64)wp[f]);
            }
        }
    }
    if (!(ws.pad & 4)) return;
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd(&g_done, 1u); }
    bar((u32)k.qpad + np);
    i64 *acc = (i64 *)((ws.pad & 2) ? s.ab1 : s.ab0);
    unsigned short *o = (unsigned short *)s.out;
    for (i64 i = (i64)pb * TB + threadIdx.x; i < s.n; i += (i64)np * TB) {
        i64 v = __ldcg(acc + i);
        o[i] = fix2half(v, s.sc);
        acc[i] = 0;
    }
}
#endif

extern "C" __global__ void k_one(Job k, Wins ws, Tiles T) {
    __shared__ S1 sh[TB];
    __shared__ S2 sh2[TB];
    __shared__ int tile, fm, xf;
    __shared__ S1 x1;
    __shared__ S2 x2;
    if (threadIdx.x == 0) { tile = (int)(atomicAdd(T.ticket, 1u) - T.base); fm = BIG; }
    __syncthreads();
    int b = tile;
#ifdef ES_INLINE
    if (b >= (k.nseg + TB - 1) / TB && b > 0) { ipub(k, ws, b - max((k.nseg + TB - 1) / TB, 1)); return; }
#endif
    if (b == 0 && threadIdx.x < MW) k.cnt2[threadIdx.x] = 0;
    if (b == 0 && threadIdx.x == 0 && k.qn2) *k.qn2 = 0;
    int j = b * TB + threadIdx.x;
    Carry c = *k.cin;
    bool st = c.started != 0;
    u32 tag = T.seq << 2;
    S1 v = id1();
    int f = BIG;
    if (j < k.nseg) p1_seg(k, j, v, f);
    if (f != BIG) atomicMin(&fm, f);
    bscan(v, sh, OpS1());
    if (threadIdx.x == 0) {
        S1 agg = sh[TB - 1];
        int fa = fm;
        S1 ex = id1();
        int exf = BIG;
        if (b == 0) {
            T.i1[0] = agg; T.inf[0] = fa;
            __threadfence();
            *(volatile u32 *)&T.f1[0] = tag | 2u;
        } else {
            T.a1[b] = agg; T.af[b] = fa;
            __threadfence();
            *(volatile u32 *)&T.f1[b] = tag | 1u;
            for (int m = b - 1; m >= 0; --m) {
                u32 g;
                do { g = ldf(&T.f1[m]); } while ((g & ~3u) != tag || !(g & 3u));
                __threadfence();
                if (g & 2u) { ex = OpS1()(ld1(&T.i1[m]), ex); exf = min(exf, ldi(&T.inf[m])); break; }
                ex = OpS1()(ld1(&T.a1[m]), ex); exf = min(exf, ldi(&T.af[m]));
            }
            T.i1[b] = OpS1()(ex, agg); T.inf[b] = min(exf, fa);
            __threadfence();
            *(volatile u32 *)&T.f1[b] = tag | 2u;
        }
        x1 = ex; xf = min(exf, fa);
    }
    __syncthreads();
    S1 e = OpS1()(x1, threadIdx.x ? sh[threadIdx.x - 1] : id1());
    int f0 = xf;
    int lim = st ? 0 : f0;
    e = entry1(k, e, lim);
    S2 o = id2();
    u64 falls = 0, part = 0;
    if (j < k.nseg) p2_seg(k, j, e, c, f0, lim, o, falls, part);
    bscan(o, sh2, OpS2());
    if (threadIdx.x == 0) {
        S2 agg = sh2[TB - 1];
        S2 ex = id2();
        if (b == 0) {
            T.i2[0] = agg;
            __threadfence();
            *(volatile u32 *)&T.f2[0] = tag | 2u;
        } else {
            T.a2[b] = agg;
            __threadfence();
            *(volatile u32 *)&T.f2[b] = tag | 1u;
            for (int m = b - 1; m >= 0; --m) {
                u32 g;
                do { g = ldf(&T.f2[m]); } while ((g & ~3u) != tag || !(g & 3u));
                __threadfence();
                if (g & 2u) { ex = OpS2()(ld2(&T.i2[m]), ex); break; }
                ex = OpS2()(ld2(&T.a2[m]), ex);
            }
            T.i2[b] = OpS2()(ex, agg);
            __threadfence();
            *(volatile u32 *)&T.f2[b] = tag | 2u;
        }
        x2 = ex;
    }
    __syncthreads();
    S2 q = OpS2()(x2, threadIdx.x ? sh2[threadIdx.x - 1] : id2());
    if (falls) atomicAdd(&k.stats[0], falls);
    if (part) atomicAdd(&k.stats[1], part);
#ifdef ES_INLINE
    if (j < k.nseg) fill_seg(k, ws, j, e, q, c, st, f0, lim);
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd(&g_done, 1u); }
#else
    if (j >= k.nseg) return;
    fill_seg(k, ws, j, e, q, c, st, f0, lim);
#endif
}

extern "C" __global__ void k_pub(ushort4 *c, float4 *o, i64 n4) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (i64)gridDim.x * blockDim.x) {
        ushort4 v = c[i];
        o[i] = make_float4((float)min((u32)v.x, CLIP), (float)min((u32)v.y, CLIP), (float)min((u32)v.z, CLIP), (float)min((u32)v.w, CLIP));
        c[i] = make_ushort4(0, 0, 0, 0);
    }
}
