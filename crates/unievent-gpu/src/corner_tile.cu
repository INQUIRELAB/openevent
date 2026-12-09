
#define FULLM 0xFFFFFFFFu

extern "C" __global__ void c_cnt(const Ctx *kp, const S2 *s2, const S2 *pre2, u32 *segcnt) {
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
    decode(k, seg_ent(k, j), j, seg_f0(k), [&](int x, int y, int, i64) {
        if (x >= W || y >= H) return;
        ++cnt;
    });
    segcnt[j] = cnt;
}

extern "C" __global__ void c_dec(const Ctx *kp, const u64 *segoff, u32 *xyp, i64 *ts) {
    Ctx k = *kp;
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg) return;
    int H = k.H, W = k.W;
    u64 g = segoff[j];
    decode(k, seg_ent(k, j), j, seg_f0(k), [&](int x, int y, int p, i64 t) {
        if (x >= W || y >= H) return;
        xyp[g] = (u32)x | ((u32)y << 14) | ((u32)(p > 0) << 28);
        ts[g] = t;
        ++g;
    });
}

extern "C" __global__ void c_rel(const i64 *ts, i64 n, const i64 *t0p, u32 *t32, int *bad) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    i64 t = ts[i], d = t - *t0p + 1;
    int b = 0;
    if (i > 0 && t < ts[i - 1]) b |= 1;
    if (d < 1 || d >= 0xFFFFFFFFLL) b |= 2;
    if (b) atomicOr(bad, b);
    t32[i] = (u32)d;
}

extern "C" __global__ void c_snap(const u32 *xyp, const u32 *t32, i64 n, i64 C, int W, i64 HW, int pol, u32 *snap) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 q = xyp[i];
    i64 K = pol ? 2 * HW : HW;
    i64 key = (pol && (q >> 28) ? HW : 0) + (i64)((q >> 14) & 0x3FFF) * W + (q & 0x3FFF);
    atomicMax(&snap[(i / C + 1) * K + key], t32[i]);
}

extern "C" __global__ void c_pscan(u32 *snap, i64 K, int S) {
    i64 k = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    u32 r = snap[k];
    for (int s = 1; s <= S; ++s) {
        i64 o = (i64)s * K + k;
        r = max(r, snap[o]);
        snap[o] = r;
    }
}

template <int N>
__device__ __forceinline__ bool ring32(const u32 *v, int mn, int mx) {
#pragma unroll
    for (int len = mn; len <= mx; ++len) {
#pragma unroll
        for (int s = 0; s < N; ++s) {
            u32 amin = 0xFFFFFFFFu, rmax = 0;
#pragma unroll
            for (int q = 0; q < len; ++q) amin = min(amin, v[(s + q) % N]);
#pragma unroll
            for (int q = len; q < N; ++q) rmax = max(rmax, v[(s + q) % N]);
            if (amin > rmax) return true;
        }
    }
    return false;
}

#define CH 4096

__device__ __forceinline__ int bucket_of(int x, int y, int pp, int k, int R, int ntx, int nty, int sx, int sy) {
    int tx = x / sx, ty = y / sy, rx = x - tx * sx, ry = y - ty * sy;
    int cx = (tx & 1) == (k & 1) ? tx : rx < R ? tx - 1 : rx >= sx - R ? tx + 1 : -1;
    int cy = (ty & 1) == (k >> 1) ? ty : ry < R ? ty - 1 : ry >= sy - R ? ty + 1 : -1;
    if (cx < 0 || cy < 0 || cx >= ntx || cy >= nty) return -1;
    return (pp * nty + cy) * ntx + cx;
}

extern "C" __global__ void __launch_bounds__(32) c_bcount(const u32 *xyp, i64 n, int R, int ntx, int nty, int sx, int sy, int pol, int nb, u32 *cnt) {
    extern __shared__ u32 h[];
    int lane = threadIdx.x;
    i64 ch = blockIdx.x;
    for (int j = lane; j < nb; j += 32) h[j] = 0;
    __syncwarp();
    i64 a = ch * CH, b = min(a + CH, n);
    for (i64 i = a + lane; i < b; i += 32) {
        u32 q = xyp[i];
        int x = q & 0x3FFF, y = (q >> 14) & 0x3FFF, pp = pol ? (int)(q >> 28) : 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int bk = bucket_of(x, y, pp, k, R, ntx, nty, sx, sy);
            if (bk >= 0) atomicAdd(&h[bk], 1u);
        }
    }
    __syncwarp();
    for (int j = lane; j < nb; j += 32) cnt[ch * nb + j] = h[j];
}

extern "C" __global__ void __launch_bounds__(32) c_bscat(const u32 *xyp, i64 n, int R, int ntx, int nty, int sx, int sy, int pol, int nb, const u32 *off, u32 *out) {
    extern __shared__ u32 h[];
    int lane = threadIdx.x;
    i64 ch = blockIdx.x;
    for (int j = lane; j < nb; j += 32) h[j] = off[ch * nb + j];
    __syncwarp();
    i64 a = ch * CH, b = min(a + CH, n);
    u32 lt = (1u << lane) - 1u;
    for (i64 base = a; base < b; base += 32) {
        i64 i = base + lane;
        bool v = i < b;
        u32 q = v ? xyp[i] : 0u;
        int x = q & 0x3FFF, y = (q >> 14) & 0x3FFF, pp = pol ? (int)(q >> 28) : 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int bk = v ? bucket_of(x, y, pp, k, R, ntx, nty, sx, sy) : -1;
            u32 peers = __match_any_sync(FULLM, bk);
            u32 at = bk >= 0 ? h[bk] : 0u;
            __syncwarp();
            if (bk >= 0) {
                out[at + __popc(peers & lt)] = (u32)i;
                if (lane == __ffs(peers) - 1) h[bk] = at + __popc(peers);
            }
            __syncwarp();
        }
    }
}

template <int DET, int TSX, int TSY>
__device__ __forceinline__ void replay(const u32 *xyp, const u32 *t32, const u32 *list, const u32 *soff, const u32 *scnt, int H, int W, int ntx, int nty, const u32 *snap, const i64 *t0p, i64 toff, double scale, double thr, unsigned char *flag, u32 *ncorner) {
    constexpr int R = DET ? 5 : 4;
    constexpr int SW = TSX + 2 * R, SH = TSY + 2 * R;
    __shared__ u32 surf[SH][SW];
    __shared__ u32 qq[32], qt[32];
    int lane = threadIdx.x;
    int nb = gridDim.x, bb = blockIdx.x, s = blockIdx.y;
    u32 len = scnt[(i64)s * nb + bb], start = soff[(i64)s * nb + bb];
    if (!len) return;
    int mp = 0, b0 = bb;
    if (!DET) { mp = b0 / (ntx * nty); b0 -= mp * ntx * nty; }
    int tx = b0 % ntx, ty = b0 / ntx;
    int x0 = tx * TSX, y0 = ty * TSY, hx0 = x0 - R, hy0 = y0 - R;
    i64 HW = (i64)H * W;
    const u32 *row = snap + (i64)s * (DET ? HW : 2 * HW) + (DET ? 0 : mp * HW);
    for (int idx = lane; idx < SH * SW; idx += 32) {
        int ly = idx / SW, lx = idx % SW;
        int gx = hx0 + lx, gy = hy0 + ly;
        surf[ly][lx] = (gx >= 0 && gy >= 0 && gx < W && gy < H) ? row[(i64)gy * W + gx] : 0u;
    }
    i64 add = DET ? *t0p - 1 + toff : 0;
    u32 nc = 0;
    for (u32 j0 = 0; j0 < len; j0 += 32) {
        int g = min(32u, len - j0);
        bool act = lane < g;
        u32 q = 0, t = 0, i = 0;
        if (act) { i = list[start + j0 + lane]; q = xyp[i]; t = t32[i]; qq[lane] = q; qt[lane] = t; }
        __syncwarp();
        int x = q & 0x3FFF, y = (q >> 14) & 0x3FFF;
        if (act && x >= x0 && x < x0 + TSX && y >= y0 && y < y0 + TSY) {
            bool c = false;
            if (!(x < R || y < R || x + R >= W || y + R >= H)) {
                u32 cm = 0;
                int lim = DET ? lane + 1 : lane;
                for (int l = 0; l < lim; ++l) {
                    u32 o = qq[l];
                    int ox = o & 0x3FFF, oy = (o >> 14) & 0x3FFF;
                    if (abs(ox - x) <= R && abs(oy - y) <= R) cm |= 1u << l;
                }
                if (!DET) {
                    auto val = [&](int dx, int dy) {
                        u32 r = surf[y + dy - hy0][x + dx - hx0];
                        u32 k2 = cm;
                        while (k2) {
                            int l = __ffs(k2) - 1;
                            k2 &= k2 - 1;
                            u32 o = qq[l];
                            if ((int)(o & 0x3FFF) == x + dx && (int)((o >> 14) & 0x3FFF) == y + dy) r = max(r, qt[l]);
                        }
                        return r;
                    };
                    u32 v[20];
#pragma unroll
                    for (int r = 0; r < 16; ++r) v[r] = val(RX3[r], RY3[r]);
                    if (ring32<16>(v, 3, 6)) {
#pragma unroll
                        for (int r = 0; r < 20; ++r) v[r] = val(RX4[r], RY4[r]);
                        c = ring32<20>(v, 4, 8);
                    }
                } else {
                    u32 w[11][11];
                    for (int dy = 0; dy < 11; ++dy)
                        for (int dx = 0; dx < 11; ++dx) w[dy][dx] = surf[y + dy - 5 - hy0][x + dx - 5 - hx0];
                    while (cm) {
                        int l = __ffs(cm) - 1;
                        cm &= cm - 1;
                        u32 o = qq[l];
                        u32 &r = w[((o >> 14) & 0x3FFF) - y + 5][(o & 0x3FFF) - x + 5];
                        r = max(r, qt[l]);
                    }
                    double sxx = 0.0, syy = 0.0, sxy = 0.0;
                    int samples = 0;
                    for (int yy = 1; yy <= 9; ++yy)
                        for (int xx = 1; xx <= 9; ++xx) {
                            if (!w[yy][xx] || !w[yy][xx + 1] || !w[yy][xx - 1] || !w[yy + 1][xx] || !w[yy - 1][xx]) continue;
                            double gx = __ddiv_rn(__dsub_rn(__dmul_rn((double)((i64)w[yy][xx + 1] + add), scale), __dmul_rn((double)((i64)w[yy][xx - 1] + add), scale)), 2.0);
                            double gy = __ddiv_rn(__dsub_rn(__dmul_rn((double)((i64)w[yy + 1][xx] + add), scale), __dmul_rn((double)((i64)w[yy - 1][xx] + add), scale)), 2.0);
                            sxx = __dadd_rn(sxx, __dmul_rn(gx, gx));
                            syy = __dadd_rn(syy, __dmul_rn(gy, gy));
                            sxy = __dadd_rn(sxy, __dmul_rn(gx, gy));
                            ++samples;
                        }
                    if (samples >= 3) {
                        double det = __dsub_rn(__dmul_rn(sxx, syy), __dmul_rn(sxy, sxy)), tr = __dadd_rn(sxx, syy);
                        c = tr > 0.0 && __dsub_rn(__ddiv_rn(det, __dmul_rn(tr, tr)), 0.04) > thr;
                    }
                }
            }
            flag[i] = c;
            nc += c;
        }
        __syncwarp();
        if (act) atomicMax(&surf[y - hy0][x - hx0], t);
        __syncwarp();
    }
    for (int o = 16; o; o >>= 1) nc += __shfl_down_sync(FULLM, nc, o);
    if (lane == 0 && nc) atomicAdd(ncorner, nc);
}

extern "C" __global__ void __launch_bounds__(32) c_rep_efast(const u32 *xyp, const u32 *t32, const u32 *list, const u32 *soff, const u32 *scnt, int H, int W, int ntx, int nty, const u32 *snap, unsigned char *flag, u32 *ncorner) {
    replay<0, 64, 32>(xyp, t32, list, soff, scnt, H, W, ntx, nty, snap, nullptr, 0, 0.0, 0.0, flag, ncorner);
}

extern "C" __global__ void __launch_bounds__(32) c_rep_harris(const u32 *xyp, const u32 *t32, const u32 *list, const u32 *soff, const u32 *scnt, int H, int W, int ntx, int nty, const u32 *snap, const i64 *t0p, i64 toff, double scale, double thr, unsigned char *flag, u32 *ncorner) {
    replay<1, 32, 32>(xyp, t32, list, soff, scnt, H, W, ntx, nty, snap, t0p, toff, scale, thr, flag, ncorner);
}

struct OpAdd64 {
    __device__ u64 operator()(const u64 &a, const u64 &b) const { return a + b; }
};

extern "C" __global__ void c_xscan(const u32 *in, u64 *out, i64 n, u64 *total) {
    __shared__ u64 sh[TB];
    i64 k = (n + TB - 1) / TB, a = min(n, (i64)threadIdx.x * k), b = min(n, a + k);
    u64 s = 0;
    for (i64 i = a; i < b; ++i) s += in[i];
    u64 inc = bscan(s, sh, OpAdd64());
    u64 r = inc - s;
    for (i64 i = a; i < b; ++i) {
        u64 x = in[i];
        out[i] = r;
        r += x;
    }
    if (threadIdx.x == TB - 1) *total = inc;
}

extern "C" __global__ void c_boff(const u32 *cnt, u32 *off, i64 S, int cps, int nb, u32 *tot) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= S * nb) return;
    i64 s = j / nb;
    int b = (int)(j - s * nb);
    u32 acc = 0;
    for (int c = 0; c < cps; ++c) {
        i64 o = (s * cps + c) * nb + b;
        u32 v = cnt[o];
        off[o] = acc;
        acc += v;
    }
    tot[j] = acc;
}

extern "C" __global__ void c_badd(u32 *off, const u64 *soff, i64 S, int cps, int nb, u32 *soff32) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= S * nb) return;
    i64 s = j / nb;
    int b = (int)(j - s * nb);
    u32 base = (u32)soff[j];
    soff32[j] = base;
    for (int c = 0; c < cps; ++c) off[(s * cps + c) * nb + b] += base;
}

extern "C" __global__ void c_t0(const i64 *ts, i64 *t0, int *has) {
    if (!*has) { *t0 = ts[0]; *has = 1; }
}

extern "C" __global__ void c_copy(const u32 *a, u32 *b, i64 n) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}
