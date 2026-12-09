typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
#define WIN_BIG 0x7FFFFFFF

struct WinSeam {
    i64 loops;
    i64 shift;
    int hv;
    int low;
    int row;
    int yv;
    int hasvb;
    int vbx;
    int vbpol;
    int started;
};

struct WinJob {
    const u16 *w;
    i64 n;
    i64 nseg;
    i64 t0;
    i64 t1;
    int seg;
    int H;
    int W;
    int Ho;
    int Wo;
    int ds;
    int bins;
    int cutoff;
    int mode;
    WinSeam seam;
};

struct WinDesc {
    i64 word_off;
    i64 n_words;
    i64 t0;
    i64 t1;
    WinSeam seam;
};

struct WS1 { int th, y, tl, vb; };
struct WS2 { int wraps, ct, g, reset; };
struct WinTiles { u32 *ticket; u32 *f1; u32 *f2; WS1 *a1; WS1 *i1; int *af; int *inf; WS2 *a2; WS2 *i2; u32 base, seq; };

#define WTY(w, i) ((u32)(w)[i] >> 12)
#define WCC(w, i) ((u32)(w)[i] & 0xFFFu)

struct WOp1 {
    __device__ __forceinline__ WS1 operator()(const WS1 &a, const WS1 &b) const {
        return {max(a.th, b.th), max(a.y, b.y), max(a.tl, b.tl), max(a.vb, b.vb)};
    }
};
struct WOp2 {
    __device__ __forceinline__ WS2 operator()(const WS2 &a, const WS2 &b) const {
        return {a.wraps + b.wraps, max(a.ct, b.ct), b.reset ? b.g : a.g + b.g, a.reset | b.reset};
    }
};

__device__ __forceinline__ WS1 wid1() { return {-1, -1, -1, -1}; }
__device__ __forceinline__ WS2 wid2() { return {0, -1, 0, 0}; }

template <class T, class Op>
__device__ __forceinline__ T wbscan(T v, T *sh, Op op) {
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

__device__ __forceinline__ u32 wldf(const u32 *p) { return *(volatile const u32 *)p; }
__device__ __forceinline__ WS1 wld1(const WS1 *p) { volatile const int *q = (volatile const int *)p; return {q[0], q[1], q[2], q[3]}; }
__device__ __forceinline__ WS2 wld2(const WS2 *p) { volatile const int *q = (volatile const int *)p; return {q[0], q[1], q[2], q[3]}; }
__device__ __forceinline__ int wldi(const int *p) { return *(volatile const int *)p; }

__device__ __forceinline__ void wbump_u8(u8 *out, i64 cell, u32 cutoff) {
    u32 *wp = (u32 *)(out + (cell & ~(i64)3));
    u32 sh = (u32)(cell & 3) * 8u;
    u32 old = *(volatile u32 *)wp;
    while (true) {
        u32 b = (old >> sh) & 0xFFu;
        if (b >= cutoff) return;
        u32 nw = (old & ~(0xFFu << sh)) | (((b + 1u) & 0xFFu) << sh);
        u32 prev = atomicCAS(wp, old, nw);
        if (prev == old) return;
        old = prev;
    }
}

__device__ __forceinline__ void wemit(int x, int y, int p, i64 t, i64 t0, i64 t1, int H, int W, int Ho, int Wo, int ds, int bins, u32 cutoff, int mode, i64 base_cell, u8 *out_u8, float *out_f32) {
    if (t < t0 || t >= t1) return;
    if ((u32)x >= (u32)W || (u32)y >= (u32)H) return;
    int ox = ds == 1 ? x : (ds == 2 ? (x >> 1) : (x / ds));
    int oy = ds == 1 ? y : (ds == 2 ? (y >> 1) : (y / ds));
    if ((u32)ox >= (u32)Wo || (u32)oy >= (u32)Ho) return;
    i64 P = (i64)Ho * Wo;
    i64 span = max(t1 - t0, 1LL);
    if (mode == 0) {
        i64 bb = min(((t - t0) * bins) / span, (i64)(bins - 1));
        i64 cell = base_cell + ((i64)(p > 0) * bins + bb) * P + (i64)oy * Wo + ox;
        wbump_u8(out_u8, cell, cutoff);
    } else if (mode == 1) {
        float pol = p > 0 ? 1.0f : -1.0f;
        float u = (float)((double)(t - t0) * (double)(bins - 1) / (double)span);
        int b0 = (int)floorf(u);
        if (b0 < 0) b0 = 0;
        if (b0 >= bins) b0 = bins - 1;
        float w1 = u - (float)b0;
        float w0 = 1.0f - w1;
        i64 pix = base_cell + (i64)oy * Wo + ox;
        if (w0 != 0.0f) atomicAdd(out_f32 + pix + (i64)b0 * P, pol * w0);
        if (b0 + 1 < bins && w1 != 0.0f) atomicAdd(out_f32 + pix + (i64)(b0 + 1) * P, pol * w1);
    } else {
        i64 bb = min(((t - t0) * bins) / span, (i64)(bins - 1));
        i64 cell = base_cell + ((i64)(p > 0) * bins + bb) * P + (i64)oy * Wo + ox;
        atomicAdd(out_f32 + cell, 1.0f);
    }
}

__device__ __forceinline__ void wp1_range(const u16 *w, int a, int b, WS1 &v, int &f) {
    for (int i = a; i < b; ++i) {
        u32 t = WTY(w, i);
        if (t <= 1u) v.y = i;
        else if (t == 6u) v.tl = i;
        else if (t == 3u) v.vb = i;
        else if (t == 8u) { v.th = i; if (f == WIN_BIG) f = i; }
    }
}

__device__ __forceinline__ WS1 wentry1(WS1 e, int lim) {
    if (e.y < lim) e.y = -1;
    if (e.tl < lim) e.tl = -1;
    if (e.vb < lim) e.vb = -1;
    if (e.th < lim) e.th = -1;
    return e;
}

__device__ __forceinline__ void wp2_range(const u16 *w, int n, int a, int b, int H, WS1 e, const WinSeam &c, int f0, WS2 &o) {
    int prev = e.th >= 0 ? (int)WCC(w, e.th) : c.started ? c.hv : (f0 < n ? max((int)WCC(w, f0) - 1, 0) : 0);
    bool row = e.y >= 0 ? (WTY(w, e.y) == 0u && WCC(w, e.y) < (u32)H) : (c.started && c.row != 0);
    for (int i = a; i < b; ++i) {
        u32 t = WTY(w, i);
        if (t <= 1u) row = t == 0u && WCC(w, i) < (u32)H;
        else if (t == 3u) { o.reset = 1; o.g = 0; }
        else if (t == 4u) {
            if (i + 2 < n && WTY(w, i + 1) == 4u && WTY(w, i + 2) == 5u && row) ++o.g;
        } else if (t == 8u) {
            int hv = (int)WCC(w, i);
            bool wr = prev >= hv + 2048;
            o.wraps += wr;
            if (hv != prev) o.ct = i;
            prev = hv;
        }
    }
}

__device__ __forceinline__ void wfill_range(const u16 *w, int n, int a, int b, WS1 e, WS2 q, const WinSeam &c, int f0, i64 t0, i64 t1, int H, int W, int Ho, int Wo, int ds, int bins, u32 cutoff, int mode, i64 base_cell, u8 *out_u8, float *out_f32) {
    if (a >= b) return;
    i64 shift = c.shift >= 0 ? c.shift : (f0 < n ? ((i64)max((int)WCC(w, f0) - 1, 0) << 12) : 0LL);
    i64 loops = (c.started ? c.loops : 0LL) + (i64)q.wraps;
    int hv = e.th >= 0 ? (int)WCC(w, e.th) : c.started ? c.hv : (f0 < n ? max((int)WCC(w, f0) - 1, 0) : 0);
    int low = (e.tl >= 0 && e.tl > q.ct) ? (int)WCC(w, e.tl) : (q.ct >= 0 ? 0 : (c.started ? c.low : 0));
    bool row = e.y >= 0 ? (WTY(w, e.y) == 0u && WCC(w, e.y) < (u32)H) : (c.started && c.row != 0);
    int yv = e.y >= 0 ? (int)WCC(w, e.y) : (c.started ? c.yv : 0);
    bool hasvb = e.vb >= 0 ? true : (c.started && c.hasvb != 0);
    int vbx = (e.vb >= 0 ? (int)(WCC(w, e.vb) & 0x7FFu) : (c.started ? c.vbx : 0)) + 32 * q.g;
    int vbpol = e.vb >= 0 ? (int)((WCC(w, e.vb) >> 11) & 1u) : (c.started ? c.vbpol : 0);
    i64 base = ((loops << 24) | ((i64)hv << 12)) - shift;
    for (int i = a; i < b; ++i) {
        u32 ty = WTY(w, i), cc = WCC(w, i);
        switch (ty) {
        case 0u: case 1u:
            row = ty == 0u && cc < (u32)H;
            yv = (int)cc;
            break;
        case 2u:
            if (row) wemit((int)(cc & 0x7FFu), yv, (int)((cc >> 11) & 1u), base + low, t0, t1, H, W, Ho, Wo, ds, bins, cutoff, mode, base_cell, out_u8, out_f32);
            break;
        case 3u:
            hasvb = true;
            vbx = (int)(cc & 0x7FFu);
            vbpol = (int)((cc >> 11) & 1u);
            break;
        case 4u:
            if (i + 2 < n && WTY(w, i + 1) == 4u && WTY(w, i + 2) == 5u && row) {
                int bx = vbx;
                vbx += 32;
                if (hasvb && bx + 32 <= W) {
                    u32 m = cc | (WCC(w, i + 1) << 12) | ((WCC(w, i + 2) & 0xFFu) << 24);
                    i64 tt = base + low;
                    while (m) {
                        int bit = __ffs(m) - 1;
                        m &= m - 1u;
                        wemit(bx + bit, yv, vbpol, tt, t0, t1, H, W, Ho, Wo, ds, bins, cutoff, mode, base_cell, out_u8, out_f32);
                    }
                }
            }
            break;
        case 6u:
            low = (int)cc;
            break;
        case 8u: {
            int nh = (int)cc;
            if (hv >= nh + 2048) ++loops;
            if (nh != hv) low = 0;
            hv = nh;
            base = ((loops << 24) | ((i64)hv << 12)) - shift;
            break;
        }
        default: break;
        }
    }
}

extern "C" __global__ void k_win_one(WinJob k, WinTiles T, i64 base_cell, u8 *out_u8, float *out_f32) {
    __shared__ WS1 sh[TB];
    __shared__ WS2 sh2[TB];
    __shared__ int tile, fm, xf;
    __shared__ WS1 x1;
    __shared__ WS2 x2;
    if (threadIdx.x == 0) { tile = (int)(atomicAdd(T.ticket, 1u) - T.base); fm = WIN_BIG; }
    __syncthreads();
    int b = tile;
    int j = b * TB + threadIdx.x;
    int n = (int)k.n;
    u32 tag = T.seq << 2;
    WS1 v = wid1();
    int f = WIN_BIG;
    if (j < (int)k.nseg) {
        int a = j * k.seg, e = min(a + k.seg, n);
        wp1_range(k.w, a, e, v, f);
    }
    if (f != WIN_BIG) atomicMin(&fm, f);
    wbscan(v, sh, WOp1());
    if (threadIdx.x == 0) {
        WS1 agg = sh[TB - 1];
        int fa = fm;
        WS1 ex = wid1();
        int exf = WIN_BIG;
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
                do { g = wldf(&T.f1[m]); } while ((g & ~3u) != tag || !(g & 3u));
                __threadfence();
                if (g & 2u) { ex = WOp1()(wld1(&T.i1[m]), ex); exf = min(exf, wldi(&T.inf[m])); break; }
                ex = WOp1()(wld1(&T.a1[m]), ex); exf = min(exf, wldi(&T.af[m]));
            }
            T.i1[b] = WOp1()(ex, agg); T.inf[b] = min(exf, fa);
            __threadfence();
            *(volatile u32 *)&T.f1[b] = tag | 2u;
        }
        x1 = ex; xf = min(exf, fa);
    }
    __syncthreads();
    WS1 e = WOp1()(x1, threadIdx.x ? sh[threadIdx.x - 1] : wid1());
    int f0 = xf;
    int lim = k.seam.started ? 0 : f0;
    e = wentry1(e, lim);
    WS2 o = wid2();
    if (j < (int)k.nseg) {
        int a = max(j * k.seg, lim), e2 = min(j * k.seg + k.seg, n);
        if (a < e2) wp2_range(k.w, n, a, e2, k.H, e, k.seam, f0, o);
    }
    wbscan(o, sh2, WOp2());
    if (threadIdx.x == 0) {
        WS2 agg = sh2[TB - 1];
        WS2 ex = wid2();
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
                do { g = wldf(&T.f2[m]); } while ((g & ~3u) != tag || !(g & 3u));
                __threadfence();
                if (g & 2u) { ex = WOp2()(wld2(&T.i2[m]), ex); break; }
                ex = WOp2()(wld2(&T.a2[m]), ex);
            }
            T.i2[b] = WOp2()(ex, agg);
            __threadfence();
            *(volatile u32 *)&T.f2[b] = tag | 2u;
        }
        x2 = ex;
    }
    __syncthreads();
    if (j >= (int)k.nseg) return;
    WS2 q = WOp2()(x2, threadIdx.x ? sh2[threadIdx.x - 1] : wid2());
    int a = max(j * k.seg, lim), e2 = min(j * k.seg + k.seg, n);
    wfill_range(k.w, n, a, e2, e, q, k.seam, f0, k.t0, k.t1, k.H, k.W, k.Ho, k.Wo, k.ds, k.bins, (u32)k.cutoff, k.mode, base_cell, out_u8, out_f32);
}

extern "C" __global__ void k_win_multi(const WinDesc *descs, int n_wins, i64 base_wid, const u16 *all_w, int H, int W, int Ho, int Wo, int ds, int bins, int cutoff, int mode, u8 *out_u8, float *out_f32) {
    __shared__ WS1 sh[TB];
    __shared__ WS2 sh2[TB];
    __shared__ int fm;
    int wid = (int)blockIdx.x;
    if (wid >= n_wins) return;
    WinDesc d = descs[wid];
    if (d.n_words <= 0 || d.t1 <= d.t0) return;
    const u16 *w = all_w + d.word_off;
    int n = (int)d.n_words;
    int seg = (n + TB - 1) / TB;
    if (seg < 1) seg = 1;
    int j = threadIdx.x;
    int a = j * seg;
    int b = min(a + seg, n);
    if (j == 0) fm = WIN_BIG;
    __syncthreads();
    WS1 v = wid1();
    int f = WIN_BIG;
    if (a < b) wp1_range(w, a, b, v, f);
    if (f != WIN_BIG) atomicMin(&fm, f);
    wbscan(v, sh, WOp1());
    __syncthreads();
    int f0 = fm;
    int lim = d.seam.started ? 0 : f0;
    WS1 e = wentry1(j ? sh[j - 1] : wid1(), lim);
    WS2 o = wid2();
    int a2 = max(a, lim);
    if (a2 < b) wp2_range(w, n, a2, b, H, e, d.seam, f0, o);
    wbscan(o, sh2, WOp2());
    WS2 q = j ? sh2[j - 1] : wid2();
    i64 ch = (mode == 1) ? (i64)bins : (2LL * bins);
    i64 base_cell = (base_wid + (i64)wid) * ch * (i64)Ho * (i64)Wo;
    if (a2 < b) wfill_range(w, n, a2, b, e, q, d.seam, f0, d.t0, d.t1, H, W, Ho, Wo, ds, bins, (u32)cutoff, mode, base_cell, out_u8, out_f32);
}
