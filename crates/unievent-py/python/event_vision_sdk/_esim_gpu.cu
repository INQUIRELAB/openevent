typedef long long i64;
typedef unsigned int u32;

struct Ev {
    unsigned short x, y;
    short p, pad;
    i64 t;
};

__device__ __forceinline__ u32 bucket_at(i64 t, int s, const i64* ts, const u32* base, const float* scale, int T) {
    while (s > 0 && t < ts[s]) s--;
    while (s < T - 1 && t >= ts[s + 1]) s++;
    u32 k = base[s + 1] - base[s];
    i64 d = t - ts[s];
    if (d < 0) return base[s];
    u32 q = (u32)((float)d * scale[s]);
    return base[s] + (q < k ? q : k - 1);
}

__device__ __forceinline__ int interval_of(i64 t, const i64* ts, int T) {
    int lo = 0, hi = T - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (ts[mid] <= t) lo = mid; else hi = mid - 1;
    }
    return lo;
}

template <int MODE>
__device__ __forceinline__ void run(const unsigned char* __restrict__ f0, const unsigned char* __restrict__ fr, int T, int n, int w, const float* __restrict__ lut_g,
                                    float* __restrict__ ref_s, i64* __restrict__ tlast_s, const i64* __restrict__ ts_g, const u32* __restrict__ base_g,
                                    const float* __restrict__ scale_g, float ct_neg, float ct_pos, i64 t_ref, i64 tw0, int nbins, i64 bin_ns,
                                    u32* __restrict__ pcount, u32* __restrict__ icount, const u32* __restrict__ poff, u32* __restrict__ hist, Ev* __restrict__ out) {
    extern __shared__ unsigned char smem[];
    float* lut = (float*)smem;
    i64* ts = (i64*)(smem + 1024);
    u32* base = (u32*)(smem + 1024 + 8 * (T + 1));
    float* scale = (float*)(smem + 1024 + 12 * (T + 1));
    for (int k = threadIdx.x; k < 256; k += blockDim.x) lut[k] = lut_g[k];
    for (int k = threadIdx.x; k <= T; k += blockDim.x) {
        ts[k] = ts_g[k];
        if (MODE == 1) {
            base[k] = base_g[k];
            scale[k] = scale_g[k];
        }
    }
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool ok = i < n;
    float ref = ok ? ref_s[i] : 0.0f;
    i64 tprev = ok ? tlast_s[i] : 0;
    float i0 = ok ? lut[f0[i]] : 0.0f;
    unsigned short x = (unsigned short)(i % w), y = (unsigned short)(i / w);
    u32 cnt = 0;
    u32 pos = (MODE == 1 && ok) ? poff[i] : 0;
    for (int s0 = 0; s0 < T; s0 += 8) {
    unsigned char v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (ok && s0 + j < T) ? fr[(size_t)(s0 + j) * n + i] : 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int s = s0 + j;
        if (s >= T) break;
        u32 ne = 0;
        if (ok) {
            float i1 = lut[v[j]];
            int pol = (i1 >= ref) ? 1 : -1;
            float ct = (i1 >= ref) ? ct_pos : ct_neg;
            float dd = fabsf(i1 - ref);
            if (dd >= ct) {
                int m = dd / ct;
                ne = (u32)m;
                i64 t0 = ts[s], t1 = ts[s + 1];
                for (int k = 0; k < m; k++) {
                    float r = (ref + (k + 1) * pol * ct - i0) / (i1 - i0);
                    i64 tv = t0 + (t1 - t0) * r;
                    i64 dt = tv - tprev;
                    if (dt > t_ref || tprev == 0) {
                        tprev = tv;
                        if (tv > 0) {
                            if (MODE == 0) {
                                cnt++;
                            } else if (MODE == 1) {
                                Ev e;
                                e.x = x; e.y = y; e.p = (short)pol; e.pad = 0; e.t = tv;
                                out[pos++] = e;
                                atomicAdd(&hist[bucket_at(tv, s, ts, base, scale, T)], 1u);
                            } else {
                                i64 d = tv - tw0;
                                if (d >= 0 && d / bin_ns < nbins) hist[(size_t)((d / bin_ns) * 2 + (pol > 0 ? 1 : 0)) * n + i] += 1u;
                            }
                        }
                    }
                }
                ref += pol * ct * m;
            }
            i0 = i1;
        }
        if (MODE == 0) {
            u32 sum = __reduce_add_sync(0xffffffffu, ne);
            if ((threadIdx.x & 31) == 0 && sum) atomicAdd(&icount[s], sum);
        }
    }
    }
    if (!ok) return;
    if (MODE == 0) {
        pcount[i] = cnt;
    } else {
        ref_s[i] = ref;
        tlast_s[i] = tprev;
    }
}

extern "C" __global__ void k_count(const unsigned char* f0, const unsigned char* fr, int T, int n, int w, const float* lut, float* ref_s, i64* tlast_s, const i64* ts,
                                   float ct_neg, float ct_pos, i64 t_ref, u32* pcount, u32* icount) {
    run<0>(f0, fr, T, n, w, lut, ref_s, tlast_s, ts, 0, 0, ct_neg, ct_pos, t_ref, 0, 0, 0, pcount, icount, 0, 0, 0);
}

extern "C" __global__ void k_emit(const unsigned char* f0, const unsigned char* fr, int T, int n, int w, const float* lut, float* ref_s, i64* tlast_s, const i64* ts,
                                  const u32* base, const float* scale, float ct_neg, float ct_pos, i64 t_ref, const u32* poff, u32* hist, Ev* out) {
    run<1>(f0, fr, T, n, w, lut, ref_s, tlast_s, ts, base, scale, ct_neg, ct_pos, t_ref, 0, 0, 0, 0, 0, poff, hist, out);
}

extern "C" __global__ void k_tensor(const unsigned char* f0, const unsigned char* fr, int T, int n, int w, const float* lut, float* ref_s, i64* tlast_s, const i64* ts,
                                    float ct_neg, float ct_pos, i64 t_ref, i64 tw0, int nbins, i64 bin_ns, u32* hist) {
    run<2>(f0, fr, T, n, w, lut, ref_s, tlast_s, ts, 0, 0, ct_neg, ct_pos, t_ref, tw0, nbins, bin_ns, 0, 0, 0, hist, 0);
}

extern "C" __global__ void k_scatter(const Ev* __restrict__ in, u32 N, const i64* __restrict__ ts_g, const u32* __restrict__ base_g, const float* __restrict__ scale_g,
                                     int T, u32* __restrict__ cur, Ev* __restrict__ out) {
    extern __shared__ unsigned char smem[];
    i64* ts = (i64*)smem;
    u32* base = (u32*)(smem + 8 * (T + 1));
    float* scale = (float*)(smem + 12 * (T + 1));
    for (int k = threadIdx.x; k <= T; k += blockDim.x) {
        ts[k] = ts_g[k];
        base[k] = base_g[k];
        scale[k] = scale_g[k];
    }
    __syncthreads();
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    Ev e = in[j];
    u32 b = bucket_at(e.t, interval_of(e.t, ts, T), ts, base, scale, T);
    unsigned act = __activemask();
    unsigned mask = __match_any_sync(act, b);
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    u32 at = 0;
    if (lane == leader) at = atomicAdd(&cur[b], (u32)__popc(mask));
    at = __shfl_sync(mask, at, leader);
    out[at + __popc(mask & ((1u << lane) - 1u))] = e;
}

__device__ __forceinline__ bool less_ev(const Ev& a, const Ev& b) {
    if (a.t != b.t) return a.t < b.t;
    if (a.y != b.y) return a.y < b.y;
    if (a.x != b.x) return a.x < b.x;
    return a.p < b.p;
}

extern "C" __global__ void k_sort_small(const u32* off, const u32* hist, int nb, Ev* out, u32* big, u32* nbig, int lim) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    u32 m = hist[b];
    if (m < 2) return;
    if (m > (u32)lim) {
        u32 k = atomicAdd(nbig, 1u);
        big[k] = b;
        return;
    }
    Ev* a = out + off[b];
    for (u32 i = 1; i < m; i++) {
        Ev v = a[i];
        int j = (int)i - 1;
        while (j >= 0 && less_ev(v, a[j])) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = v;
    }
}

#define BIG_CAP 2048

extern "C" __global__ void k_sort_big(const u32* off, const u32* hist, const u32* big, const u32* nbig, Ev* out) {
    __shared__ Ev sh[BIG_CAP];
    for (u32 q = blockIdx.x; q < *nbig; q += gridDim.x) {
        u32 b = big[q];
        u32 m = hist[b];
        Ev* a = out + off[b];
        if (m <= BIG_CAP) {
            u32 P = 1;
            while (P < m) P <<= 1;
            for (u32 i = threadIdx.x; i < P; i += blockDim.x) {
                if (i < m) {
                    sh[i] = a[i];
                } else {
                    Ev e;
                    e.x = 0xffff; e.y = 0xffff; e.p = 0x7fff; e.pad = 0; e.t = 0x7fffffffffffffffLL;
                    sh[i] = e;
                }
            }
            __syncthreads();
            for (u32 k = 2; k <= P; k <<= 1) {
                for (u32 j = k >> 1; j > 0; j >>= 1) {
                    for (u32 i = threadIdx.x; i < P; i += blockDim.x) {
                        u32 l = i ^ j;
                        if (l > i) {
                            Ev A = sh[i], B = sh[l];
                            bool sw = (i & k) == 0 ? less_ev(B, A) : less_ev(A, B);
                            if (sw) { sh[i] = B; sh[l] = A; }
                        }
                    }
                    __syncthreads();
                }
            }
            for (u32 i = threadIdx.x; i < m; i += blockDim.x) a[i] = sh[i];
        }
        __syncthreads();
    }
}

extern "C" __global__ void k_scan(const u32* in, u32* out, u32* sums, int n) {
    __shared__ u32 sh[1024];
    int i = blockIdx.x * 1024 + threadIdx.x;
    u32 v = i < n ? in[i] : 0;
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        u32 a = threadIdx.x >= o ? sh[threadIdx.x - o] : 0;
        __syncthreads();
        sh[threadIdx.x] += a;
        __syncthreads();
    }
    if (i < n) out[i] = sh[threadIdx.x] - v;
    if (threadIdx.x == 1023) sums[blockIdx.x] = sh[1023];
}

extern "C" __global__ void k_scan_sums(u32* sums, int nb, u32* total) {
    __shared__ u32 sh[1024];
    __shared__ u32 carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < nb; base += 1024) {
        int i = base + threadIdx.x;
        u32 v = i < nb ? sums[i] : 0;
        sh[threadIdx.x] = v;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            u32 a = threadIdx.x >= o ? sh[threadIdx.x - o] : 0;
            __syncthreads();
            sh[threadIdx.x] += a;
            __syncthreads();
        }
        if (i < nb) sums[i] = carry + sh[threadIdx.x] - v;
        __syncthreads();
        if (threadIdx.x == 1023) carry += sh[1023];
        __syncthreads();
    }
    if (threadIdx.x == 0) *total = carry;
}

extern "C" __global__ void k_scan_add(u32* out, const u32* sums, int n) {
    int i = blockIdx.x * 1024 + threadIdx.x;
    if (i < n) out[i] += sums[blockIdx.x];
}
