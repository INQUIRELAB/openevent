#define OES_BLOCK_EVENTS 4096
#define OES_THREADS 256
#define OES_PER (OES_BLOCK_EVENTS / OES_THREADS)

typedef long long i64;
typedef unsigned long long u64;
typedef unsigned int u32;

struct Col {
    u32 bias, w, full, nexc;
    const u32 *data, *pos, *val;
};

__device__ __forceinline__ u32 rd16(const unsigned char *b, int o) { return b[o] | (b[o + 1] << 8); }
__device__ __forceinline__ u32 rd32(const unsigned char *b, int o) { return *(const u32 *)(b + o); }

__device__ __forceinline__ u32 unpack(const u32 *d, u32 bit, u32 w) {
    u64 pair = ((u64)d[(bit >> 5) + 1] << 32) | d[bit >> 5];
    u64 mask = w >= 32 ? 0xffffffffull : ((1ull << w) - 1);
    return (u32)((pair >> (bit & 31)) & mask);
}

__device__ __forceinline__ int col_at(const unsigned char *b, int at, int n, Col &c) {
    c.bias = rd32(b, at);
    c.w = b[at + 4];
    c.full = b[at + 5];
    c.nexc = rd16(b, at + 6);
    at += 8;
    c.data = (const u32 *)(b + at);
    at += 4 * ((n * c.w + 31) / 32 + 1);
    if (c.nexc) {
        c.pos = (const u32 *)(b + at);
        at += 4 * ((c.nexc * 12 + 31) / 32 + 1);
        c.val = (const u32 *)(b + at);
        at += 4 * ((c.nexc * c.full + 31) / 32 + 1);
    }
    return at;
}

template <typename T>
__device__ __forceinline__ void load_col(const Col &c, int n, T *out) {
    for (int i = threadIdx.x; i < n; i += OES_THREADS)
        out[i] = (T)(int)(c.w ? unpack(c.data, i * c.w, c.w) + c.bias : c.bias);
    __syncthreads();
    for (int k = threadIdx.x; k < (int)c.nexc; k += OES_THREADS) {
        int i = unpack(c.pos, k * 12, 12);
        out[i] = (T)(int)(unpack(c.val, k * c.full, c.full) + c.bias);
    }
}

template <typename T>
__device__ void scan_inclusive(T *a, int n, T *warp_tot) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int s = tid * OES_PER;
    T loc[OES_PER];
    T run = 0;
#pragma unroll
    for (int k = 0; k < OES_PER; ++k) {
        run += (s + k < n) ? a[s + k] : (T)0;
        loc[k] = run;
    }
    T v = run;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        T u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    if (lane == 31) warp_tot[wid] = v;
    __syncthreads();
    if (wid == 0) {
        T z = lane < OES_THREADS / 32 ? warp_tot[lane] : (T)0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            T u = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += u;
        }
        if (lane < OES_THREADS / 32) warp_tot[lane] = z;
    }
    __syncthreads();
    T off = v - run + (wid ? warp_tot[wid - 1] : (T)0);
#pragma unroll
    for (int k = 0; k < OES_PER; ++k)
        if (s + k < n) a[s + k] = loc[k] + off;
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(OES_THREADS)
oes_decode(const unsigned char *file, const u64 *offs, const u64 *firsts, int nb,
           ulonglong2 *out, int *hist, int W, int H, int mode) {
    int bi = blockIdx.x;
    if (bi >= nb) return;
    const unsigned char *b = file + offs[bi];
    extern __shared__ __align__(16) unsigned char sm[];
    i64 *tt = (i64 *)sm;
    int *yy = (int *)(tt + OES_BLOCK_EVENTS);
    int *xx = yy + OES_BLOCK_EVENTS;
    int *st = xx + OES_BLOCK_EVENTS;
    int *dx = st + OES_BLOCK_EVENTS;
    i64 *wt64 = (i64 *)(dx + OES_BLOCK_EVENTS);
    int *wt32 = (int *)(wt64 + 32);

    int n_ev = rd16(b, 0), nr = rd16(b, 2), flags = b[4];
    i64 t0 = (i64)(((u64)rd32(b, 12) << 32) | rd32(b, 8));
    int y0 = rd16(b, 16), x0 = rd16(b, 18);
    Col cdt, cdy, cx, cl, cdx;
    int at = 24;
    at = col_at(b, at, nr, cdt);
    at = col_at(b, at, nr, cdy);
    at = col_at(b, at, nr, cx);
    at = col_at(b, at, nr, cl);
    at = col_at(b, at, n_ev - nr, cdx);
    const u32 *pol = (const u32 *)(b + at);

    load_col<i64>(cdt, nr, tt);
    load_col<int>(cdy, nr, yy);
    load_col<int>(cx, nr, xx);
    load_col<int>(cl, nr, st);
    load_col<int>(cdx, n_ev - nr, dx);
    __syncthreads();
    for (int r = threadIdx.x; r < nr; r += OES_THREADS) st[r] += 1;
    __syncthreads();
    scan_inclusive<i64>(tt, nr, wt64);
    scan_inclusive<int>(yy, nr, wt32);
    if (flags & 1) scan_inclusive<int>(xx, nr, wt32);
    scan_inclusive<int>(st, nr, wt32);

    u64 first = firsts[bi];
    int pm = (flags & 2) ? 2 : 1, pa = (flags & 2) ? -1 : 0;
    int xb = (flags & 1) ? x0 : 0;
    for (int r = threadIdx.x; r < nr; r += OES_THREADS) {
        int end = st[r];
        int e = r ? st[r - 1] : 0;
        int d = e - r;
        i64 t = t0 + tt[r];
        int y = y0 + yy[r];
        int x = xb + xx[r];
        for (; e < end; ++e) {
            int p = ((pol[e >> 5] >> (e & 31)) & 1) * pm + pa;
            if (mode == 0) {
                u64 lo = (u64)(x & 0xffff) | ((u64)(y & 0xffff) << 16) | ((u64)(p & 0xffff) << 32);
                out[first + e] = make_ulonglong2(lo, (u64)t);
            } else {
                int c = p > 0 ? 1 : 0;
                if (x >= 0 && x < W && y >= 0 && y < H) atomicAdd(&hist[(c * H + y) * W + x], 1);
            }
            if (e + 1 < end) x += dx[d++];
        }
    }
}
