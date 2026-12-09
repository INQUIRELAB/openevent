struct Stem { const i64 *wq; u64 st[MW]; int F, OH, OW, K, S, P; };

extern "C" __global__ void k_stem(const u32 *q, const u32 *qn, u32 qcap, Stem s) {
    u32 n = min(*qn, qcap);
    int lane = threadIdx.x & 31;
    u32 nw = (gridDim.x * blockDim.x) >> 5;
    for (u32 i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; i < n; i += nw) {
        u32 r = q[i];
        int px = (int)(r & 1023u), py = (int)((r >> 10) & 1023u), ch = (int)((r >> 20) & 127u), w = (int)(r >> 27);
        u64 *acc = (u64 *)s.st[w];
        if (!acc) continue;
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
}

__device__ __forceinline__ unsigned short fix2half(i64 v, int sc) {
    if (v == 0) return 0;
    u32 sign = v < 0 ? 0x8000u : 0u;
    u64 a = v < 0 ? (u64)(-v) : (u64)v;
    int e = 63 - __clzll((long long)a) - sc;
    int E = max(e, -14);
    int sh = E - 10 + sc;
    u64 m;
    if (sh <= 0) m = a << (-sh);
    else if (sh >= 64) m = 0;
    else {
        m = a >> sh;
        u64 rem = a & ((1ull << sh) - 1), hf = 1ull << (sh - 1);
        if (rem > hf || (rem == hf && (m & 1))) ++m;
    }
    u64 bits = ((u64)(E + 14) << 10) + m;
    if (bits >= 0x7C00u) bits = 0x7C00u;
    return (unsigned short)(sign | (u32)bits);
}

extern "C" __global__ void k_stem_pub(i64 *acc, unsigned short *out, const i64 *bq, i64 n, int F, int sc) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        i64 v = acc[i] + (bq ? bq[i % F] : 0);
        out[i] = fix2half(v, sc);
        acc[i] = 0;
    }
}
