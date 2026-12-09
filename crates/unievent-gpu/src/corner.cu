typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;
#define IMAX 9223372036854775807LL
#define IMIN (-IMAX - 1LL)

#define TY(i) ((u32)w[i] >> 12)
#define CC(i) ((u32)w[i] & 0xFFFu)

struct Info { i64 f0, tmax, events; int flags, pad; };
struct S1 { i64 th, y, tl, vb; };
struct S2 { i64 wraps, ct, g; int reset, pad; };
struct Ent { i64 base, loops, low, y, vb, tl, th; int hv, g; };

struct Ctx {
    const u16 *w; i64 n, nseg; int seg, fmt;
    Ent *ent; Info *info;
    int H, W;
};

struct OpS1 {
    __device__ S1 operator()(const S1 &a, const S1 &b) const { return {max(a.th, b.th), max(a.y, b.y), max(a.tl, b.tl), max(a.vb, b.vb)}; }
};
struct OpS2 {
    __device__ S2 operator()(const S2 &a, const S2 &b) const { return {a.wraps + b.wraps, max(a.ct, b.ct), b.reset ? b.g : a.g + b.g, a.reset | b.reset, 0}; }
};

__device__ __forceinline__ S1 id1() { return {-1, -1, -1, -1}; }
__device__ __forceinline__ S2 id2() { return {0, -1, 0, 0, 0}; }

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

extern "C" __global__ void c_init(const Ctx *kp) {
    kp->info->f0 = IMAX;
    kp->info->tmax = IMIN;
    kp->info->events = 0;
    kp->info->flags = 0;
}

extern "C" __global__ void c_p1(const Ctx *kp, S1 *s1, S1 *agg) {
    __shared__ S1 sh[TB];
    __shared__ i64 fm;
    Ctx k = *kp;
    const u16 *w = k.w;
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

extern "C" __global__ void c_s1(const S1 *agg, S1 *pre, i64 nb) {
    __shared__ S1 sh[TB];
    scan_one(agg, pre, nb, id1(), OpS1(), sh);
}

extern "C" __global__ void c_p2(const Ctx *kp, const S1 *s1, const S1 *pre1, S2 *s2, S2 *agg) {
    __shared__ S1 sh[TB];
    __shared__ S2 sh2[TB];
    __shared__ int bad;
    Ctx k = *kp;
    const u16 *w = k.w;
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
        bool b2 = false;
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
                o.wraps += wr;
                if (hv != prev) o.ct = i;
                prev = hv;
            }
        }
        s2[j] = o;
        if (b2) bad = 1;
    }
    S2 r = bscan(o, sh2, OpS2());
    if (threadIdx.x == TB - 1) agg[blockIdx.x] = r;
    if (threadIdx.x == 0 && bad) atomicOr(&k.info->flags, 8);
}

extern "C" __global__ void c_s2(const S2 *agg, S2 *pre, i64 nb) {
    __shared__ S2 sh[TB];
    scan_one(agg, pre, nb, id2(), OpS2(), sh);
}

template <class F>
__device__ __forceinline__ void decode(const Ctx &k, const Ent &e, i64 j, i64 f0, F &&emit) {
    if (k.fmt == 1) {
        const uint2 *r = (const uint2 *)k.w;
        i64 a = j * k.seg, b = min(a + k.seg, k.n);
        for (i64 i = a; i < b; ++i) {
            uint2 q = r[i];
            int d = (int)q.y;
            emit(d & 0x3FFF, (d >> 14) & 0x3FFF, (d >> 28) & 0xF, (i64)q.x);
        }
        return;
    }
    const u16 *w = k.w;
    i64 a = max(j * k.seg, f0), b = min(j * k.seg + k.seg, k.n);
    if (a >= b) return;
    i64 shift = (i64)max((int)CC(f0) - 1, 0) << 12;
    i64 loops = e.loops, base = e.base, low = e.low;
    int prev = e.hv, g = e.g;
    bool row = e.y >= 0 && TY(e.y) == 0 && CC(e.y) < (u32)k.H;
    u32 yv = e.y >= 0 ? CC(e.y) : 0;
    bool hasvb = e.vb >= 0;
    u32 vbc = hasvb ? CC(e.vb) : 0;
    for (i64 i = a; i < b; ++i) {
        u32 t = TY(i), c = CC(i);
        switch (t) {
        case 0: case 1:
            row = t == 0 && c < (u32)k.H; yv = c; break;
        case 2:
            if (row) emit((int)(c & 0x7FF), (int)yv, (int)((c >> 11) & 1), base + low);
            break;
        case 3:
            hasvb = true; vbc = c; g = 0; break;
        case 4:
            if (i + 2 < k.n && TY(i + 1) == 4 && TY(i + 2) == 5 && row) {
                int bx = (int)(vbc & 0x7FF) + 32 * g;
                ++g;
                if (hasvb && bx + 32 <= k.W) {
                    u32 m = c | (CC(i + 1) << 12) | ((CC(i + 2) & 0xFF) << 24);
                    int p = (int)((vbc >> 11) & 1);
                    i64 tt = base + low;
                    while (m) {
                        int bit = __ffs(m) - 1;
                        m &= m - 1;
                        emit(bx + bit, (int)yv, p, tt);
                    }
                }
            }
            break;
        case 6:
            low = c; break;
        case 8: {
            int hv = (int)c;
            if (prev >= hv + 2048) ++loops;
            if (hv != prev) low = 0;
            prev = hv;
            base = ((loops << 24) | ((i64)hv << 12)) - shift;
            break;
        }
        default: break;
        }
    }
}

__device__ __forceinline__ Ent seg_ent(const Ctx &k, i64 j) {
    Ent e = {0, 0, 0, -1, -1, -1, -1, 0, 0};
    if (k.fmt == 0) e = k.ent[j];
    return e;
}

__device__ __forceinline__ i64 seg_f0(const Ctx &k) { return k.fmt == 1 ? 0 : k.info->f0; }

extern "C" __global__ void c_count(const Ctx *kp, const S2 *s2, const S2 *pre2, u32 *segcnt, u32 *pixcnt) {
    __shared__ S2 sh2[TB];
    Ctx k = *kp;
    i64 j = (i64)blockIdx.x * TB + threadIdx.x;
    if (k.fmt == 0) {
        const u16 *w = k.w;
        i64 f0 = k.info->f0;
        S2 v = j < k.nseg ? s2[j] : id2();
        bscan(v, sh2, OpS2());
        S2 x = OpS2()(pre2[blockIdx.x], threadIdx.x ? sh2[threadIdx.x - 1] : id2());
        if (j < k.nseg) {
            Ent e = k.ent[j];
            i64 shift = f0 < k.n ? (i64)max((int)CC(f0) - 1, 0) << 12 : 0;
            e.loops = x.wraps;
            e.base = e.th >= 0 ? ((x.wraps << 24) | ((i64)CC(e.th) << 12)) - shift : 0;
            e.low = e.tl >= 0 && e.tl > x.ct ? (i64)CC(e.tl) : 0;
            e.g = x.reset ? (int)x.g : 0;
            k.ent[j] = e;
        }
    }
    if (j >= k.nseg) return;
    u32 cnt = 0;
    int H = k.H, W = k.W;
    i64 HW = (i64)H * W;
    decode(k, seg_ent(k, j), j, seg_f0(k), [&](int x, int y, int p, i64) {
        if (x >= W || y >= H) return;
        ++cnt;
        atomicAdd(pixcnt + (p > 0 ? HW : 0) + (i64)y * W + x, 1u);
    });
    segcnt[j] = cnt;
}

extern "C" __global__ void c_keys(const Ctx *kp, const u64 *segoff, u64 *key, i64 *ts, int *xs, int *ys, unsigned char *ps, int dump) {
    Ctx k = *kp;
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg) return;
    int H = k.H, W = k.W;
    i64 HW = (i64)H * W;
    u64 g = segoff[j];
    decode(k, seg_ent(k, j), j, seg_f0(k), [&](int x, int y, int p, i64 t) {
        if (x >= W || y >= H) return;
        u64 pp = (u64)((p > 0 ? HW : 0) + (i64)y * W + x);
        key[g] = (pp << 32) | g;
        ts[g] = t;
        if (dump) { xs[g] = x; ys[g] = y; ps[g] = (unsigned char)(p > 0); }
        ++g;
    });
}

__constant__ signed char RX3[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
__constant__ signed char RY3[16] = {3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};
__constant__ signed char RX4[20] = {0, 1, 2, 3, 4, 4, 4, 3, 2, 1, 0, -1, -2, -3, -4, -4, -4, -3, -2, -1};
__constant__ signed char RY4[20] = {4, 4, 3, 2, 1, 0, -1, -2, -3, -4, -4, -4, -3, -2, -1, 0, 1, 2, 3, 4};

__device__ __forceinline__ i64 sae_at(i64 qq, u32 g, const u32 *pixoff, const u32 *pixcnt, const u32 *sg, const i64 *ts, const i64 *sae0) {
    u32 lo = pixoff[qq], hi = lo + pixcnt[qq];
    if (lo == hi || sg[lo] >= g) return sae0[qq];
    while (hi - lo > 1) {
        u32 mid = (lo + hi) >> 1;
        if (sg[mid] < g) lo = mid; else hi = mid;
    }
    return ts[lo];
}

template <int N>
__device__ __forceinline__ bool ring(const i64 *v, int mn, int mx) {
    for (int len = mn; len <= mx; ++len) {
        for (int s = 0; s < N; ++s) {
            i64 amin = IMAX, rmax = IMIN;
            for (int q = 0; q < len; ++q) amin = min(amin, v[(s + q) % N]);
            for (int q = len; q < N; ++q) rmax = max(rmax, v[(s + q) % N]);
            if (amin > rmax) return true;
        }
    }
    return false;
}

__device__ __forceinline__ bool efast_step(int x, int y, int p, u32 g, int H, int W, const u32 *pixoff, const u32 *pixcnt, const u32 *sg, const i64 *ts, const i64 *sae0) {
    if (x < 4 || y < 4 || x + 4 >= W || y + 4 >= H) return false;
    i64 base = (p > 0 ? (i64)H * W : 0);
    i64 v[20];
    for (int r = 0; r < 16; ++r) v[r] = sae_at(base + (i64)(y + RY3[r]) * W + x + RX3[r], g, pixoff, pixcnt, sg, ts, sae0);
    if (!ring<16>(v, 3, 6)) return false;
    for (int r = 0; r < 20; ++r) v[r] = sae_at(base + (i64)(y + RY4[r]) * W + x + RX4[r], g, pixoff, pixcnt, sg, ts, sae0);
    return ring<20>(v, 4, 8);
}

extern "C" __global__ void c_efast(const Ctx *kp, const u64 *segoff, const u32 *pixoff, const u32 *pixcnt, const u32 *sg, const i64 *ts, const i64 *sae0, unsigned char *flag, u32 *ncorner) {
    Ctx k = *kp;
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg) return;
    int H = k.H, W = k.W;
    u64 g = segoff[j];
    u32 nc = 0;
    decode(k, seg_ent(k, j), j, seg_f0(k), [&](int x, int y, int p, i64) {
        if (x >= W || y >= H) return;
        bool c = efast_step(x, y, p, (u32)g, H, W, pixoff, pixcnt, sg, ts, sae0);
        flag[g] = c;
        nc += c;
        ++g;
    });
    if (nc) atomicAdd(ncorner, nc);
}

extern "C" __global__ void c_efast_ev(const u64 *key, i64 n, int H, int W, const u32 *pixoff, const u32 *pixcnt, const u32 *sg, const i64 *ts, const i64 *sae0, unsigned char *flag, u32 *ncorner) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    i64 g = sg[i];
    u64 pp = key[g] >> 32;
    i64 HW = (i64)H * W;
    int p = pp >= (u64)HW;
    i64 r = (i64)pp - (p ? HW : 0);
    int y = (int)(r / W), x = (int)(r % W);
    bool c = efast_step(x, y, p, (u32)g, H, W, pixoff, pixcnt, sg, ts, sae0);
    flag[g] = c;
    if (c) atomicAdd(ncorner, 1u);
}

extern "C" __global__ void c_carry(const u32 *pixoff, const u32 *pixcnt, const u32 *sg, const i64 *ts, i64 *sae0, i64 npix) {
    i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= npix) return;
    u32 c = pixcnt[q];
    if (c) sae0[q] = ts[pixoff[q] + c - 1];
}

__device__ __forceinline__ i64 sae_le(i64 qq, u32 g, const u32 *pixoff, const u32 *pixcnt, const u32 *sg, const i64 *ts, const i64 *sae0) {
    u32 lo = pixoff[qq], hi = lo + pixcnt[qq];
    if (lo == hi || sg[lo] > g) return sae0[qq];
    while (hi - lo > 1) {
        u32 mid = (lo + hi) >> 1;
        if (sg[mid] <= g) lo = mid; else hi = mid;
    }
    return ts[lo];
}

__device__ __forceinline__ bool harris_step(int x, int y, u32 g, int H, int W, const u32 *pixoff, const u32 *pixcnt, const u32 *sg, const i64 *ts, const i64 *sae0, i64 toff, double scale, double thr) {
    if (x < 5 || y < 5 || x + 5 >= W || y + 5 >= H) return false;
    i64 v[11][11];
    for (int dy = -5; dy <= 5; ++dy)
        for (int dx = -5; dx <= 5; ++dx) {
            if ((dx == -5 || dx == 5) && (dy == -5 || dy == 5)) continue;
            i64 r = sae_le((i64)(y + dy) * W + x + dx, g, pixoff, pixcnt, sg, ts, sae0);
            v[dy + 5][dx + 5] = r == IMIN ? IMIN : r + toff;
        }
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    int samples = 0;
    for (int yy = 1; yy <= 9; ++yy)
        for (int xx = 1; xx <= 9; ++xx) {
            if (v[yy][xx] == IMIN || v[yy][xx + 1] == IMIN || v[yy][xx - 1] == IMIN || v[yy + 1][xx] == IMIN || v[yy - 1][xx] == IMIN) continue;
            double gx = ((double)v[yy][xx + 1] * scale - (double)v[yy][xx - 1] * scale) / 2.0;
            double gy = ((double)v[yy + 1][xx] * scale - (double)v[yy - 1][xx] * scale) / 2.0;
            sxx += gx * gx;
            syy += gy * gy;
            sxy += gx * gy;
            ++samples;
        }
    if (samples < 3) return false;
    double det = sxx * syy - sxy * sxy, tr = sxx + syy;
    if (tr <= 0.0) return false;
    return det / (tr * tr) - 0.04 > thr;
}

extern "C" __global__ void c_harris_ev(const u64 *key, i64 n, int H, int W, const u32 *pixoff, const u32 *pixcnt, const u32 *sg, const i64 *ts, const i64 *sae0, i64 toff, double scale, double thr, unsigned char *flag, u32 *ncorner) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    i64 g = sg[i];
    u64 pp = key[g] >> 32;
    i64 HW = (i64)H * W;
    i64 r = (i64)pp % HW;
    int y = (int)(r / W), x = (int)(r % W);
    bool c = harris_step(x, y, (u32)g, H, W, pixoff, pixcnt, sg, ts, sae0, toff, scale, thr);
    flag[g] = c;
    if (c) atomicAdd(ncorner, 1u);
}
