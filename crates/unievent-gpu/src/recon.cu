struct OpSum {
    __device__ i64 operator()(i64 a, i64 b) const { return a + b; }
};

extern "C" __global__ void k_off(Ctx k, const S3 *pre3, i64 N, i64 *off, i64 *t0, i64 *t1) {
    __shared__ i64 sh[TB];
    i64 j = (i64)blockIdx.x * TB + threadIdx.x;
    i64 c = 0;
    if (j < k.nseg) evt3_segment(k, j, [&](int, int, int, i64) { ++c; });
    i64 inc = bscan(c, sh, OpSum());
    if (j >= k.nseg) return;
    i64 g = pre3[blockIdx.x].ev + inc - c;
    off[j] = g;
    if (j == k.nseg - 1) off[k.nseg] = g + c;
    if (c == 0) return;
    evt3_segment(k, j, [&](int, int, int, i64 t) {
        i64 r = g % N;
        if (r == 0) t0[g / N] = t;
        if (r == N - 1) t1[g / N] = t;
        ++g;
    });
}

extern "C" __global__ void k_vox(Ctx k, const i64 *off, const i64 *t0, const i64 *t1, i64 N, i64 w0, i64 nw, int B, double alpha, double cth, float *vox, float *hpf) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k.nseg) return;
    i64 g = off[j];
    i64 lo = w0 * N, hi = (w0 + nw) * N;
    if (off[j + 1] <= lo || g >= hi) return;
    int H = k.H, W = k.W;
    i64 P = (i64)H * W;
    evt3_segment(k, j, [&](int x, int y, int p, i64 t) {
        i64 gi = g++;
        if (gi < lo || gi >= hi || x >= W || y >= H) return;
        i64 ww = gi / N;
        i64 a = t0[ww], b = t1[ww];
        double dT = b > a ? (double)(b - a) : 1.0;
        double ts = (double)(B - 1) * (double)(t - a) / dT;
        double ti = floor(ts);
        float dt = (float)(ts - ti);
        float pol = p > 0 ? 1.0f : -1.0f;
        int bi = (int)ti;
        i64 base = (ww - w0) * B * P + (i64)y * W + x;
        if (vox) {
            if (bi < B) atomicAdd(vox + base + (i64)bi * P, pol * (1.0f - dt));
            if (bi + 1 < B) atomicAdd(vox + base + (i64)(bi + 1) * P, pol * dt);
        }
        if (hpf) atomicAdd(hpf + (ww - w0) * P + (i64)y * W + x, (float)(cth * exp(-alpha * 1e-6 * (double)(b - t))) * pol);
    });
}

extern "C" __global__ void k_hpf(const float *s, const i64 *t1, i64 w0, i64 nw, i64 P, double alpha, float *state, float *out) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    float L = state[i];
    for (i64 w = 0; w < nw; ++w) {
        i64 ww = w0 + w;
        float d = ww > 0 ? (float)exp(-alpha * 1e-6 * (double)(t1[ww] - t1[ww - 1])) : 0.0f;
        L = L * d + s[w * P + i];
        out[w * P + i] = L;
    }
    state[i] = L;
}
