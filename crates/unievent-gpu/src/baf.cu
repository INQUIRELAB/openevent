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

extern "C" __global__ void b_init(const Ctx *kp) {
    kp->info->f0 = IMAX;
    kp->info->tmax = IMIN;
    kp->info->events = 0;
    kp->info->flags = 0;
}

extern "C" __global__ void b_p1(const Ctx *kp, S1 *s1, S1 *agg) {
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

extern "C" __global__ void b_s1(const S1 *agg, S1 *pre, i64 nb) {
    __shared__ S1 sh[TB];
    scan_one(agg, pre, nb, id1(), OpS1(), sh);
}

extern "C" __global__ void b_p2(const Ctx *kp, const S1 *s1, const S1 *pre1, S2 *s2, S2 *agg) {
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

extern "C" __global__ void b_s2(const S2 *agg, S2 *pre, i64 nb) {
    __shared__ S2 sh[TB];
    scan_one(agg, pre, nb, id2(), OpS2(), sh);
}

template <class R, class F>
__device__ __forceinline__ void decode_r(const Ctx &k, const Ent &e, i64 j, i64 f0, R &&rd, F &&emit) {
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
        u32 v = rd(i), t = v >> 12, c = v & 0xFFFu;
        switch (t) {
        case 0: case 1:
            row = t == 0 && c < (u32)k.H; yv = c; break;
        case 2:
            if (row) emit((int)(c & 0x7FF), (int)yv, (int)((c >> 11) & 1), base + low);
            break;
        case 3:
            hasvb = true; vbc = c; g = 0; break;
        case 4:
            if (i + 2 < k.n && (rd(i + 1) >> 12) == 4 && (rd(i + 2) >> 12) == 5 && row) {
                int bx = (int)(vbc & 0x7FF) + 32 * g;
                ++g;
                if (hasvb && bx + 32 <= k.W) {
                    u32 m = c | ((rd(i + 1) & 0xFFFu) << 12) | ((rd(i + 2) & 0xFFu) << 24);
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

template <class F>
__device__ __forceinline__ void decode(const Ctx &k, const Ent &e, i64 j, i64 f0, F &&emit) {
    const u16 *w = k.w;
    decode_r(k, e, j, f0, [&](i64 i) -> u32 { return w[i]; }, emit);
}

#ifndef SEGS
#define SEGS 128
#endif
#define SROW (SEGS + 2)

__device__ __forceinline__ void stage(const Ctx &k, u16 *sh) {
    i64 base = (i64)blockIdx.x * TB * SEGS;
    for (int idx = threadIdx.x; idx < TB * SEGS; idx += TB) {
        i64 gi = base + idx;
        sh[(idx / SEGS) * SROW + idx % SEGS] = gi < k.n ? k.w[gi] : (u16)0;
    }
    {
        int s = threadIdx.x;
        i64 gi = base + (i64)(s + 1) * SEGS;
        sh[s * SROW + SEGS] = gi < k.n ? k.w[gi] : (u16)0;
        sh[s * SROW + SEGS + 1] = gi + 1 < k.n ? k.w[gi + 1] : (u16)0;
    }
    __syncthreads();
}

template <class F>
__device__ __forceinline__ void decode_sh(const Ctx &k, const Ent &e, i64 j, i64 f0, const u16 *sh, F &&emit) {
    if (k.fmt == 1) { decode(k, e, j, f0, emit); return; }
    const u16 *row = sh + threadIdx.x * SROW;
    i64 a0 = j * SEGS;
    decode_r(k, e, j, f0, [&](i64 i) -> u32 { return row[i - a0]; }, emit);
}

__device__ __forceinline__ Ent seg_ent(const Ctx &k, i64 j) {
    Ent e = {0, 0, 0, -1, -1, -1, -1, 0, 0};
    if (k.fmt == 0) e = k.ent[j];
    return e;
}

__device__ __forceinline__ i64 seg_f0(const Ctx &k) { return k.fmt == 1 ? 0 : k.info->f0; }

template <bool SH>
__device__ __forceinline__ void count_body(const Ctx &k, const S2 *s2, const S2 *pre2, u32 *segcnt, u16 *sh) {
    __shared__ S2 sh2[TB];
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
    if (SH) stage(k, sh);
    if (j >= k.nseg) return;
    u32 cnt = 0;
    int H = k.H, W = k.W;
    auto f = [&](int x, int y, int, i64) { cnt += x < W && y < H; };
    if (SH) decode_sh(k, seg_ent(k, j), j, seg_f0(k), sh, f);
    else decode(k, seg_ent(k, j), j, seg_f0(k), f);
    segcnt[j] = cnt;
}

template <bool SH>
__device__ __forceinline__ void cols_body(const Ctx &k, const u64 *segoff, u32 *pix, i64 *ts, unsigned char *ps, u16 *sh) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (SH) stage(k, sh);
    if (j >= k.nseg) return;
    int H = k.H, W = k.W;
    u64 g = segoff[j];
    auto f = [&](int x, int y, int p, i64 t) {
        if (x >= W || y >= H) return;
        pix[g] = (u32)y * (u32)W + (u32)x;
        ts[g] = t;
        ps[g] = (unsigned char)(p > 0);
        ++g;
    };
    if (SH) decode_sh(k, seg_ent(k, j), j, seg_f0(k), sh, f);
    else decode(k, seg_ent(k, j), j, seg_f0(k), f);
}

extern "C" __global__ void b_count(const Ctx *kp, const S2 *s2, const S2 *pre2, u32 *segcnt) {
    count_body<false>(*kp, s2, pre2, segcnt, nullptr);
}

extern "C" __global__ void b_cols(const Ctx *kp, const u64 *segoff, u32 *pix, i64 *ts, unsigned char *ps) {
    cols_body<false>(*kp, segoff, pix, ts, ps, nullptr);
}

extern "C" __global__ void b_count_sh(const Ctx *kp, const S2 *s2, const S2 *pre2, u32 *segcnt) {
    __shared__ u16 sh[TB * SROW];
    count_body<true>(*kp, s2, pre2, segcnt, sh);
}

extern "C" __global__ void b_cols_sh(const Ctx *kp, const u64 *segoff, u32 *pix, i64 *ts, unsigned char *ps) {
    __shared__ u16 sh[TB * SROW];
    cols_body<true>(*kp, segoff, pix, ts, ps, sh);
}

extern "C" __global__ void b_gather(const u32 *sg, i64 n, const i64 *ts, const u32 *pix, i64 *tsrt, u32 *pixs) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 g = sg[i], q = pix[g];
    tsrt[i] = ts[g];
    pixs[i] = q;
}

extern "C" __global__ void b_bounds(const u32 *pixs, i64 n, u32 *pixoff, u32 *pixend) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 q = pixs[i];
    if (i == 0 || pixs[i - 1] != q) pixoff[q] = (u32)i;
    if (i == n - 1 || pixs[i + 1] != q) pixend[q] = (u32)i + 1;
}

extern "C" __global__ void b_compact(const unsigned char *keep, const u32 *pos, i64 n, const u32 *pix, const i64 *ts, const unsigned char *ps, int W, u16 *ox, u16 *oy, unsigned char *op, i64 *ot) {
    i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n || !keep[g]) return;
    u32 o = pos[g] - 1, q = pix[g];
    ox[o] = (u16)(q % (u32)W);
    oy[o] = (u16)(q / (u32)W);
    op[o] = ps[g];
    ot[o] = ts[g];
}

__device__ __forceinline__ bool off(u32 q, const u32 *mask) { return mask && ((mask[q >> 5] >> (q & 31)) & 1u); }

__device__ __forceinline__ bool near(u32 q, u32 g, i64 t, i64 dt, const u32 *pixoff, const u32 *pixend, const u32 *sg, const i64 *tsrt) {
    u32 hi = pixend[q];
    if (hi == 0) return false;
    u32 lo = pixoff[q];
    if (sg[lo] >= g) return false;
    while (hi - lo > 1) {
        u32 mid = (lo + hi) >> 1;
        if (sg[mid] < g) lo = mid; else hi = mid;
    }
    return t - tsrt[lo] <= dt;
}

extern "C" __global__ void b_hot(const u32 *pixoff, const u32 *pixend, i64 npix, u32 hot, u32 *mask) {
    i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= npix) return;
    u32 e = pixend[q];
    if (e && e - pixoff[q] > hot) atomicOr(mask + (q >> 5), 1u << (q & 31));
}

extern "C" __global__ void b_baf(const u32 *sg, i64 n, const u32 *pixs, int H, int W, const u32 *pixoff, const u32 *pixend, const i64 *tsrt, const u32 *mask, i64 dt, int minsup, int cross, unsigned char *keep, u32 *nkeep) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 g = sg[i], pp = pixs[i];
    bool kept = false;
    if (!off(pp, mask)) {
        i64 t = tsrt[i];
        int y = (int)(pp / (u32)W), x = (int)(pp % (u32)W), s = 0;
        for (int dy = -1; dy <= 1 && !kept; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if ((dx == 0 && dy == 0) || (cross && dx != 0 && dy != 0)) continue;
                int nx = x + dx, ny = y + dy;
                if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
                u32 q = (u32)ny * (u32)W + (u32)nx;
                if (off(q, mask)) continue;
                if (near(q, g, t, dt, pixoff, pixend, sg, tsrt) && ++s >= minsup) { kept = true; break; }
            }
    }
    keep[g] = kept;
    unsigned b = __ballot_sync(__activemask(), kept);
    if ((threadIdx.x & 31) == __ffs(__activemask()) - 1 && b) atomicAdd(nkeep, (u32)__popc(b));
}
