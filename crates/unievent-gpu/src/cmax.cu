
struct OpAdd {
    __device__ i64 operator()(i64 a, i64 b) const { return a + b; }
};

__device__ __forceinline__ Ent cm_ent(const Ctx &k, i64 j, i64 &f0) {
    f0 = k.fmt == 1 ? 0 : k.info->f0;
    Ent e = {0, 0, 0, -1, -1, -1, -1, 0, 0};
    if (k.fmt == 0) e = k.ent[j];
    return e;
}

extern "C" __global__ void cm_count(Ctx k, i64 *cnt) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg) return;
    i64 f0;
    Ent e = cm_ent(k, j, f0);
    i64 c = 0;
    evt3_walk(k, e, j, f0, [&](int, int, int, i64) { ++c; });
    cnt[j] = c;
}

extern "C" __global__ void cm_scan(const i64 *cnt, i64 *off, i64 nseg) {
    __shared__ i64 sh[TB];
    scan_one(cnt, off, nseg, (i64)0, OpAdd(), sh);
}

extern "C" __global__ void cm_lut(int W, int H, float fx, float fy, float cx, float cy, float k1, float k2, float p1, float p2, float k3, float2 *lut) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= W * H) return;
    float xd = ((float)(i % W) - cx) / fx, yd = ((float)(i / W) - cy) / fy;
    float x = xd, y = yd;
    for (int it = 0; it < 30; ++it) {
        float r2 = x * x + y * y;
        float rad = 1.f + r2 * (k1 + r2 * (k2 + r2 * k3));
        float dx = 2.f * p1 * x * y + p2 * (r2 + 2.f * x * x);
        float dy = p1 * (r2 + 2.f * y * y) + 2.f * p2 * x * y;
        x = (xd - dx) / rad;
        y = (yd - dy) / rad;
    }
    lut[i] = make_float2(x, y);
}

__device__ __forceinline__ void cm_step(float4 *ev, i64 &o, const float2 *lut, int W, i64 L, int x, int y, i64 t) {
    i64 w = t / L;
    float2 b = lut[(i64)y * W + x];
    float dt = (float)((double)(t - w * L) - 0.5 * (double)L) * 1e-6f;
    ev[o++] = make_float4(b.x, b.y, dt, __int_as_float((int)w));
}

extern "C" __global__ void cm_events(Ctx k, const i64 *off, const float2 *lut, i64 L, float4 *ev) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg) return;
    i64 f0;
    Ent e = cm_ent(k, j, f0);
    i64 o = off[j];
    int W = k.W;
    evt3_walk(k, e, j, f0, [&](int x, int y, int, i64 t) { cm_step(ev, o, lut, W, L, x, y, t); });
}

extern "C" __global__ void cm_wstart(const float4 *ev, i64 n, i64 nwin, i64 *ws) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    i64 w = __float_as_int(ev[i].w);
    i64 wp = i ? (i64)__float_as_int(ev[i - 1].w) : -1;
    for (i64 q = wp + 1; q <= w && q <= nwin; ++q) ws[q] = i;
    if (i == n - 1)
        for (i64 q = w + 1; q <= nwin; ++q) ws[q] = n;
}

__device__ __forceinline__ void cm_hyp(int kk, int n, int D, float d, const float *c, float *h) {
    float m = 0.5f * (float)(n - 1);
    int r = kk;
    for (int a = 0; a < D; ++a) {
        h[a] = c[a] + d * ((float)(r % n) - m);
        r /= n;
    }
}

__device__ __forceinline__ void cm_vote(float *img, int Wi, int Hi, float u, float v) {
    float fu = floorf(u), fv = floorf(v);
    int x0 = (int)fu, y0 = (int)fv;
    float ax = u - fu, ay = v - fv;
    if (x0 >= 0 && y0 >= 0 && x0 < Wi && y0 < Hi) atomicAdd(img + y0 * Wi + x0, (1.f - ax) * (1.f - ay));
    if (x0 + 1 >= 0 && y0 >= 0 && x0 + 1 < Wi && y0 < Hi) atomicAdd(img + y0 * Wi + x0 + 1, ax * (1.f - ay));
    if (x0 >= 0 && y0 + 1 >= 0 && x0 < Wi && y0 + 1 < Hi) atomicAdd(img + (y0 + 1) * Wi + x0, (1.f - ax) * ay);
    if (x0 + 1 >= 0 && y0 + 1 >= 0 && x0 + 1 < Wi && y0 + 1 < Hi) atomicAdd(img + (y0 + 1) * Wi + x0 + 1, ax * ay);
}

__device__ __forceinline__ bool cm_warp(int model, const float *h, float4 q, float fx, float fy, float cx, float cy, float &u, float &v) {
    if (model == 1) {
        u = fx * q.x + cx - h[0] * q.z;
        v = fy * q.y + cy - h[1] * q.z;
        return true;
    }
    float tx = h[0] * q.z, ty = h[1] * q.z, tz = h[2] * q.z;
    float bx = q.x, by = q.y, bz = 1.f;
    float a2 = tx * tx + ty * ty + tz * tz;
    float rx, ry, rz;
    if (a2 < 1e-14f) {
        rx = bx + (ty * bz - tz * by);
        ry = by + (tz * bx - tx * bz);
        rz = bz + (tx * by - ty * bx);
    } else {
        float an = sqrtf(a2), sn, cs;
        __sincosf(an, &sn, &cs);
        float kx = tx / an, ky = ty / an, kz = tz / an;
        float kb = (kx * bx + ky * by + kz * bz) * (1.f - cs);
        rx = bx * cs + (ky * bz - kz * by) * sn + kx * kb;
        ry = by * cs + (kz * bx - kx * bz) * sn + ky * kb;
        rz = bz * cs + (kx * by - ky * bx) * sn + kz * kb;
    }
    if (rz <= 1e-6f) return false;
    u = fx * rx / rz + cx;
    v = fy * ry / rz + cy;
    return true;
}

extern "C" __global__ void cm_score(const float4 *ev, const i64 *ws, const float *ctr, const float *tab, int model, int n, float d, int s, int Wi, int Hi, int R, int blur, float fx, float fy, float cx, float cy, int slice0, i64 cap, i64 only_below, float *part) {
    extern __shared__ float img[];
    __shared__ float ps[32], pq[32];
    int sl = slice0 + blockIdx.y, kk = blockIdx.x, K = gridDim.x;
    int D = model == 0 ? 3 : 2;
    float h[3] = {0.f, 0.f, 0.f};
    if (tab) {
        const float *c = tab + ((i64)sl * K + kk) * 3;
        for (int a = 0; a < D; ++a) h[a] = c[a];
    } else {
        cm_hyp(kk, n, D, d, ctr + (i64)sl * 3, h);
    }
    int hb = blur ? 1 : 0;
    int r0 = blockIdx.z * R, Hr = min(R, Hi - r0);
    int b0 = max(0, r0 - hb), b1 = min(Hi, r0 + Hr + hb), Hb = b1 - b0;
    int P = Wi * Hb;
    for (int i = threadIdx.x; i < P; i += blockDim.x) img[i] = 0.f;
    __syncthreads();
    i64 e0 = ws[sl], e1 = ws[sl + 1];
    if (only_below > 0 && e1 - e0 >= only_below) e1 = e0;
    float is = 1.f / (float)s, o = 0.5f * is - 0.5f;
    i64 st = cap > 0 ? max((i64)1, (e1 - e0 + cap - 1) / cap) : 1;
    for (i64 i = e0 + threadIdx.x * st; i < e1; i += (i64)blockDim.x * st) {
        float u, v;
        if (cm_warp(model, h, ev[i], fx, fy, cx, cy, u, v)) {
            if (model == 1) {
                unsigned z = (unsigned)i * 2654435761u;
                z ^= z >> 15;
                z *= 2246822519u;
                z ^= z >> 13;
                u += (float)(z & 0xFFFFu) * (1.f / 65536.f) - 0.5f;
                v += (float)(z >> 16) * (1.f / 65536.f) - 0.5f;
            }
            cm_vote(img, Wi, Hb, u * is + o, v * is + o - (float)b0);
        }
    }
    __syncthreads();
    float a = 0.f, b = 0.f;
    int Q = Wi * Hr, ro = r0 - b0;
    for (int i = threadIdx.x; i < Q; i += blockDim.x) {
        int x = i % Wi, y = i / Wi + ro;
        float z;
        if (blur) {
            const float wt[3] = {0.25f, 0.5f, 0.25f};
            z = 0.f;
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = y + dy;
                if (yy < 0 || yy >= Hb) continue;
                const float *row = img + yy * Wi;
                float rs = wt[1] * row[x];
                if (x > 0) rs += wt[0] * row[x - 1];
                if (x + 1 < Wi) rs += wt[2] * row[x + 1];
                z += wt[dy + 1] * rs;
            }
        } else {
            z = img[y * Wi + x];
        }
        a += z;
        b += z * z;
    }
    for (int m = 16; m; m >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, m);
        b += __shfl_xor_sync(0xffffffffu, b, m);
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) { ps[wid] = a; pq[wid] = b; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float A = 0.f, B = 0.f;
        for (int q = 0; q < nw; ++q) { A += ps[q]; B += pq[q]; }
        float *q = part + (((i64)blockIdx.y * K + kk) * gridDim.z + blockIdx.z) * 2;
        q[0] = A;
        q[1] = B;
    }
}

extern "C" __global__ void cm_cand(const float *ctr, i64 nwin, int R, float *tab) {
    i64 sl = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (sl >= nwin) return;
    int K = 2 * R + 2;
    float *t = tab + sl * K * 3;
    for (int j = 0; j < K; ++j) {
        i64 src = sl;
        if (j > 0 && j < K - 1) {
            i64 off = (j + 1) / 2;
            src = (j & 1) ? sl - off : sl + off;
            if (src < 0 || src >= nwin) src = sl;
        }
        for (int a = 0; a < 3; ++a) t[j * 3 + a] = j == K - 1 ? 0.f : ctr[src * 3 + a];
    }
}

__device__ __forceinline__ float cm_var(const float *q, int T, float P) {
    float A = 0.f, B = 0.f;
    for (int t = 0; t < T; ++t) { A += q[2 * t]; B += q[2 * t + 1]; }
    float mu = A / P;
    return B / P - mu * mu;
}

extern "C" __global__ void cm_next(const float *part, const float *tab, int K, int T, float P, int n, int model, float d, float gate, int slice0, float *ctr, float *best) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int sl = slice0 + blockIdx.x;
    const float *sc = part + (i64)blockIdx.x * K * T * 2;
    int kc = tab ? 0 : (K - 1) / 2;
    float vc = cm_var(sc + (i64)kc * T * 2, T, P);
    float bv = vc;
    int bi = kc;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float z = cm_var(sc + (i64)i * T * 2, T, P);
        if (z > bv) { bv = z; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int m = blockDim.x >> 1; m; m >>= 1) {
        if (threadIdx.x < m) {
            float z = sv[threadIdx.x + m];
            int zi = si[threadIdx.x + m];
            int ci = si[threadIdx.x];
            if (z > sv[threadIdx.x] || (z == sv[threadIdx.x] && ci != kc && (zi == kc || zi < ci))) { sv[threadIdx.x] = z; si[threadIdx.x] = zi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (gate > 0.f && sv[0] < vc * (1.f + gate)) { sv[0] = vc; si[0] = kc; }
        int D = model == 0 ? 3 : 2;
        float h[3];
        float *c = ctr + (i64)sl * 3;
        if (tab) {
            const float *tc = tab + ((i64)sl * K + si[0]) * 3;
            for (int a = 0; a < D; ++a) c[a] = tc[a];
        } else {
            cm_hyp(si[0], n, D, d, c, h);
            for (int a = 0; a < D; ++a) c[a] = h[a];
        }
        best[sl] = sv[0];
    }
}

extern "C" __global__ void cm_mid(const float4 *ev, const i64 *ws, i64 nwin, float *mid) {
    i64 w = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nwin) return;
    i64 a = ws[w], b = ws[w + 1];
    mid[w] = b > a ? 0.5f * (ev[a].z + ev[b - 1].z) : 0.f;
}

extern "C" __global__ void cm_shift(float4 *ev, i64 n, const float *mid) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ev[i].z -= mid[__float_as_int(ev[i].w)];
}

extern "C" __global__ void cm_stash(float *ctr, float *best, float *bak, i64 nwin) {
    i64 w = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nwin) return;
    for (int a = 0; a < 3; ++a) { bak[w * 4 + a] = ctr[w * 3 + a]; ctr[w * 3 + a] = 0.f; }
    bak[w * 4 + 3] = best[w];
}

extern "C" __global__ void cm_gate(float *ctr, float *best, const float *bak, const i64 *ws, i64 nwin, float gate, i64 below) {
    i64 w = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nwin) return;
    bool keep = below > 0 ? ws[w + 1] - ws[w] < below : bak[w * 4 + 3] <= best[w] * (1.f + gate);
    if (!keep) {
        for (int a = 0; a < 3; ++a) ctr[w * 3 + a] = bak[w * 4 + a];
        best[w] = bak[w * 4 + 3];
    }
}
