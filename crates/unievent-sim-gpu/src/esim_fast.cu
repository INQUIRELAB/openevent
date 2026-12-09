#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

static constexpr float DEAD_SENTINEL = -1e9f;

static void build_lin_log_lut(float lut[256], double knee) {
    double f = (knee > 0.0) ? ((1.0 / knee) * std::log(knee)) : 0.0;
    for (int u = 0; u < 256; ++u) {
        double x = (double)u;
        double y = (knee > 0.0) ? ((x <= knee) ? (x * f) : std::log(x)) : std::log(std::max(x, 1e-9));
        lut[u] = (float)(std::round(y * 1e8) / 1e8);
    }
}

__constant__ float c_lut[256];
__constant__ int c_slab_beg[65];

static __device__ __forceinline__ int64_t wrap_sub_i64(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a - (uint64_t)b);
}

__global__ void __launch_bounds__(256, 6) k_p1_u32(
    const uint32_t* __restrict__ frames4,
    float* __restrict__ slab_ref,
    uint32_t* __restrict__ slab_cnt,
    float* __restrict__ state_ref,
    uint8_t* __restrict__ state_dead,
    int has_state,
    int S, int HW, float ct_neg, float ct_pos)
{
    __shared__ float s_lut[256];
    if (threadIdx.x < 256) s_lut[threadIdx.x] = c_lut[threadIdx.x];
    __syncthreads();
    const int HW4 = HW >> 2;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= HW4) return;
    const int base = i4 << 2;
    const uint32_t* p = frames4 + i4;
    uint32_t u0_4 = __ldg(p);
    uint8_t pu0 = (uint8_t)(u0_4 & 255u), pu1 = (uint8_t)((u0_4 >> 8) & 255u);
    uint8_t pu2 = (uint8_t)((u0_4 >> 16) & 255u), pu3 = (uint8_t)(u0_4 >> 24);
    float r0, r1, r2, r3;
    uint32_t dead = 0;
    if (has_state) {
        r0 = state_ref[base + 0]; r1 = state_ref[base + 1];
        r2 = state_ref[base + 2]; r3 = state_ref[base + 3];
        if (state_dead[base + 0]) dead |= 1u;
        if (state_dead[base + 1]) dead |= 2u;
        if (state_dead[base + 2]) dead |= 4u;
        if (state_dead[base + 3]) dead |= 8u;
    } else {
        r0 = s_lut[pu0]; r1 = s_lut[pu1]; r2 = s_lut[pu2]; r3 = s_lut[pu3];
    }

    for (int s = 0; s < S; ++s) {
        size_t soff = (size_t)s * HW + base;
        slab_ref[soff + 0] = (dead & 1u) ? DEAD_SENTINEL : r0;
        slab_ref[soff + 1] = (dead & 2u) ? DEAD_SENTINEL : r1;
        slab_ref[soff + 2] = (dead & 4u) ? DEAD_SENTINEL : r2;
        slab_ref[soff + 3] = (dead & 8u) ? DEAD_SENTINEL : r3;
        uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        int tb = c_slab_beg[s], te = c_slab_beg[s + 1];
        for (int t = tb; t < te; ++t) {
            uint32_t u = __ldg(p + (size_t)(t + 1) * HW4);
            #define SCNT(ub, pu, ref, cnt, dbit) do { \
                if (!(dead & (1u << dbit))) { \
                    float i1 = s_lut[ub]; \
                    float diff = i1 - ref; \
                    float ct = (i1 >= ref) ? ct_pos : ct_neg; \
                    float ad = fabsf(diff); \
                    if (ad >= ct) { \
                        int pol = (i1 >= ref) ? 1 : -1; \
                        int n = (int)(ad / ct); \
                        ref += (float)pol * ct * (float)n; \
                        if ((ub) == (pu)) { dead |= (1u << dbit); } \
                        else { cnt += (uint32_t)n; } \
                    } \
                    pu = (ub); \
                } \
            } while (0)
            SCNT((uint8_t)(u & 255u), pu0, r0, c0, 0);
            SCNT((uint8_t)((u >> 8) & 255u), pu1, r1, c1, 1);
            SCNT((uint8_t)((u >> 16) & 255u), pu2, r2, c2, 2);
            SCNT((uint8_t)(u >> 24), pu3, r3, c3, 3);
            #undef SCNT
        }
        slab_cnt[soff + 0] = c0; slab_cnt[soff + 1] = c1;
        slab_cnt[soff + 2] = c2; slab_cnt[soff + 3] = c3;
    }
    state_ref[base + 0] = r0; state_ref[base + 1] = r1;
    state_ref[base + 2] = r2; state_ref[base + 3] = r3;
    state_dead[base + 0] = (uint8_t)((dead & 1u) != 0);
    state_dead[base + 1] = (uint8_t)((dead & 2u) != 0);
    state_dead[base + 2] = (uint8_t)((dead & 4u) != 0);
    state_dead[base + 3] = (uint8_t)((dead & 8u) != 0);
}

__global__ void __launch_bounds__(256, 6) k_p1_u8(
    const uint8_t* __restrict__ frames,
    float* __restrict__ slab_ref,
    uint32_t* __restrict__ slab_cnt,
    float* __restrict__ state_ref,
    uint8_t* __restrict__ state_dead,
    int has_state,
    int S, int HW, float ct_neg, float ct_pos)
{
    __shared__ float s_lut[256];
    if (threadIdx.x < 256) s_lut[threadIdx.x] = c_lut[threadIdx.x];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HW) return;
    const uint8_t* p = frames + i;
    uint8_t pu = __ldg(p);
    float ref = has_state ? state_ref[i] : s_lut[pu];
    bool dead = has_state ? (state_dead[i] != 0) : false;

    for (int s = 0; s < S; ++s) {
        size_t soff = (size_t)s * HW + i;
        slab_ref[soff] = dead ? DEAD_SENTINEL : ref;
        uint32_t cnt = 0;
        int tb = c_slab_beg[s], te = c_slab_beg[s + 1];
        for (int t = tb; t < te; ++t) {
            if (!dead) {
                uint8_t ub = __ldg(p + (size_t)(t + 1) * HW);
                float i1 = s_lut[ub];
                float diff = i1 - ref;
                float ct = (i1 >= ref) ? ct_pos : ct_neg;
                float ad = fabsf(diff);
                if (ad >= ct) {
                    int pol = (i1 >= ref) ? 1 : -1;
                    int n = (int)(ad / ct);
                    ref += (float)pol * ct * (float)n;
                    if (ub == pu) dead = true;
                    else cnt += (uint32_t)n;
                }
                pu = ub;
            }
        }
        slab_cnt[soff] = cnt;
    }
    state_ref[i] = ref;
    state_dead[i] = dead ? 1 : 0;
}

__global__ void k_extract_seg_offs(const uint32_t* __restrict__ d_soff, uint32_t* __restrict__ d_seg_off, int S, int HW) {
    int s = threadIdx.x;
    if (s <= S) d_seg_off[s] = d_soff[(size_t)s * HW];
}

__global__ void __launch_bounds__(256, 6) k_p2_slab_emit(
    const uint8_t* __restrict__ frames,
    const float* __restrict__ slab_ref,
    const uint32_t* __restrict__ slab_off,
    const float* __restrict__ d_t0_f,
    const float* __restrict__ d_dt_f,
    uint64_t* __restrict__ g_out,
    uint32_t* __restrict__ d_zeros,
    int H, int W, float ct_neg, float ct_pos)
{
    __shared__ float s_lut[256];
    if (threadIdx.x < 256) s_lut[threadIdx.x] = c_lut[threadIdx.x];
    __syncthreads();

    const int HW = H * W;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    if (i >= HW) return;

    const size_t soff = (size_t)s * HW + i;
    uint32_t off = slab_off[soff];
    uint32_t off_end = slab_off[soff + 1];
    if (off == off_end) return;

    const int tb = c_slab_beg[s], te = c_slab_beg[s + 1];
    const uint8_t* p = frames + i;
    uint8_t u0 = __ldg(p + (size_t)tb * HW);
    float i0 = s_lut[u0];
    float ref = slab_ref[soff];
    if (ref < -1e6f) return;

    const uint32_t xy = ((uint32_t)(i / W) << 12) | ((uint32_t)(i % W) << 1);
    int64_t tp = 0;
    bool resid = (fabsf(i0 - ref) >= ((i0 >= ref) ? ct_pos : ct_neg));
    uint32_t z_local = 0;
    const float ct2_pos = 1.999999f * ct_pos;
    const float ct2_neg = 1.999999f * ct_neg;

    for (int t = tb; t < te; ++t) {
        uint8_t u1 = __ldg(p + (size_t)(t + 1) * HW);
        if (u1 == u0 && !resid) continue;
        float i1 = s_lut[u1];
        float diff = i1 - ref;
        bool pos = (i1 >= ref);
        float ct = pos ? ct_pos : ct_neg;
        float ad = fabsf(diff);
        if (ad >= ct) {
            int pol = pos ? 1 : -1;
            int n = (ad < (pos ? ct2_pos : ct2_neg)) ? 1 : (int)(ad / ct);
            float rb = ref;
            ref += (float)pol * ct * (float)n;
            if (u1 == u0) break;
            resid = (fabsf(i1 - ref) >= ((i1 >= ref) ? ct_pos : ct_neg));
            float di = i1 - i0;
            float t0_f = __ldg(d_t0_f + t);
            float dt_f = __ldg(d_dt_f + t);
            uint32_t xyp = xy | (uint32_t)(pol > 0);
            if (n == 1) {
                float r = (rb + (float)pol * ct - i0) / di;
                int64_t ts = (int64_t)__fmaf_rn(dt_f, r, t0_f);
                if (wrap_sub_i64(ts, tp) > 0 || tp == 0) {
                    tp = ts;
                    if (ts > 0) g_out[off++] = ((uint64_t)ts << 23) | xyp;
                    else { g_out[off++] = 0ULL; z_local++; }
                } else { g_out[off++] = 0ULL; z_local++; }
            } else {
                for (int e = 0; e < n; ++e) {
                    float r = (rb + (float)(e + 1) * (float)pol * ct - i0) / di;
                    int64_t ts = (int64_t)__fmaf_rn(dt_f, r, t0_f);
                    if (wrap_sub_i64(ts, tp) > 0 || tp == 0) {
                        tp = ts;
                        if (ts > 0) g_out[off++] = ((uint64_t)ts << 23) | xyp;
                        else { g_out[off++] = 0ULL; z_local++; }
                    } else { g_out[off++] = 0ULL; z_local++; }
                }
            }
        } else {
            resid = false;
        }
        u0 = u1; i0 = i1;
    }
    if (z_local) atomicAdd(d_zeros, z_local);
}

__global__ void __launch_bounds__(256, 6) k_direct_tensor_slab(
    const uint8_t* __restrict__ frames,
    const float* __restrict__ slab_ref,
    const uint32_t* __restrict__ slab_cnt,
    const int64_t* __restrict__ d_ts,
    const float* __restrict__ d_t0_f,
    const float* __restrict__ d_dt_f,
    uint32_t* __restrict__ hist,
    int HW, int S, float ct_neg, float ct_pos, int64_t t_begin, int64_t bin_ns, int nbins)
{
    __shared__ float s_lut[256];
    if (threadIdx.x < 256) s_lut[threadIdx.x] = c_lut[threadIdx.x];
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    if (i >= HW) return;

    const size_t soff = (size_t)s * HW + i;
    if (slab_cnt[soff] == 0) return;

    const int tb = c_slab_beg[s], te = c_slab_beg[s + 1];
    const int bin_tb = (int)((__ldg(d_ts + tb) - t_begin) / bin_ns);
    const int bin_te = (int)((__ldg(d_ts + te) - t_begin) / bin_ns);

    const uint8_t* p = frames + i;
    uint8_t u0 = __ldg(p + (size_t)tb * HW);
    float i0 = s_lut[u0];
    float ref = slab_ref[soff];
    if (ref < -1e6f) return;

    int64_t tp = 0;
    bool resid = (fabsf(i0 - ref) >= ((i0 >= ref) ? ct_pos : ct_neg));
    int cur_bin = -1;
    uint32_t cur_on = 0, cur_off = 0;

    auto flush_bin = [&]() {
        if (cur_bin < 0) return;
        bool boundary = (s > 0 && cur_bin <= bin_tb) || (s + 1 < S && cur_bin >= bin_te);
        if (!boundary) {
            if (cur_off) hist[((size_t)cur_bin * 2 + 0) * HW + i] += cur_off;
            if (cur_on)  hist[((size_t)cur_bin * 2 + 1) * HW + i] += cur_on;
        } else {
            if (cur_off) atomicAdd(&hist[((size_t)cur_bin * 2 + 0) * HW + i], cur_off);
            if (cur_on)  atomicAdd(&hist[((size_t)cur_bin * 2 + 1) * HW + i], cur_on);
        }
    };

    for (int t = tb; t < te; ++t) {
        uint8_t u1 = __ldg(p + (size_t)(t + 1) * HW);
        if (u1 == u0 && !resid) continue;
        float i1 = s_lut[u1];
        float diff = i1 - ref;
        float ct = (i1 >= ref) ? ct_pos : ct_neg;
        float ad = fabsf(diff);
        if (ad >= ct) {
            int pol = (i1 >= ref) ? 1 : -1;
            int n = (int)(ad / ct);
            float rb = ref;
            ref += (float)pol * ct * (float)n;
            if (u1 == u0) break;
            resid = (fabsf(i1 - ref) >= ((i1 >= ref) ? ct_pos : ct_neg));
            float di = i1 - i0;
            float t0_f = __ldg(d_t0_f + t);
            float dt_f = __ldg(d_dt_f + t);
            for (int e = 0; e < n; ++e) {
                float r = (rb + (float)(e + 1) * (float)pol * ct - i0) / di;
                int64_t ts = (int64_t)__fmaf_rn(dt_f, r, t0_f);
                if (wrap_sub_i64(ts, tp) > 0 || tp == 0) {
                    tp = ts;
                    if (ts > 0 && ts >= t_begin) {
                        int64_t b64 = (ts - t_begin) / bin_ns;
                        if (b64 >= 0 && b64 < nbins) {
                            int b = (int)b64;
                            if (b != cur_bin) {
                                flush_bin();
                                cur_bin = b; cur_on = 0; cur_off = 0;
                            }
                            if (pol > 0) cur_on++; else cur_off++;
                        }
                    }
                }
            }
        } else {
            resid = false;
        }
        u0 = u1; i0 = i1;
    }
    flush_bin();
}

static int bit_width_u64(uint64_t v) {
    int b = 0;
    while (v) { v >>= 1; b++; }
    return b ? b : 1;
}

struct EsimFastCtx {
    int W, H, HW;
    float ct_pos, ct_neg;
    double knee;
    cudaStream_t st, st_cp;
    cudaEvent_t ev_p1;
    uint8_t* d_frames;
    size_t d_frames_cap;
    int64_t* d_ts;
    float* d_t0_f;
    float* d_dt_f;
    int d_ts_cap;
    float* d_state_ref;
    uint8_t* d_state_dead;
    float* d_sref;
    uint32_t* d_scnt;
    uint32_t* d_soff;
    uint32_t* d_zeros;
    uint32_t* d_seg_off;
    int s_cap;
    void* d_scan_tmp;
    size_t scan_cap;
    uint64_t* d_out;
    uint64_t* d_sorted;
    size_t out_cap;
    void* d_sort_tmp;
    size_t sort_cap;
    uint32_t* d_hist;
    size_t hist_cap;
    uint32_t* h_seg_off;
    uint32_t* h_zeros;
    uint8_t* h_pin_frames;
    size_t h_pin_cap;
    uint64_t* h_pin_out;
    size_t h_pin_out_cap;
    uint32_t last_raw;
    uint32_t last_zeros;
    int has_state;
};

static int ensure_frames(EsimFastCtx* c, size_t bytes, int T) {
    if (bytes > c->d_frames_cap) {
        if (c->d_frames) cudaFree(c->d_frames);
        if (cudaMalloc(&c->d_frames, bytes) != cudaSuccess) return -1;
        c->d_frames_cap = bytes;
    }
    if (T > c->d_ts_cap) {
        if (c->d_ts) cudaFree(c->d_ts);
        if (c->d_t0_f) cudaFree(c->d_t0_f);
        if (c->d_dt_f) cudaFree(c->d_dt_f);
        if (cudaMalloc(&c->d_ts, (size_t)T * sizeof(int64_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&c->d_t0_f, (size_t)T * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&c->d_dt_f, (size_t)T * sizeof(float)) != cudaSuccess) return -1;
        c->d_ts_cap = T;
    }
    return 0;
}

static int ensure_slabs(EsimFastCtx* c, int S) {
    if (S <= c->s_cap) return 0;
    size_t SHW = (size_t)S * c->HW;
    if (c->d_sref) cudaFree(c->d_sref);
    if (c->d_scnt) cudaFree(c->d_scnt);
    if (c->d_soff) cudaFree(c->d_soff);
    if (c->d_seg_off) cudaFree(c->d_seg_off);
    if (cudaMalloc(&c->d_sref, SHW * sizeof(float)) != cudaSuccess) return -1;
    if (cudaMalloc(&c->d_scnt, (SHW + 1) * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&c->d_soff, (SHW + 1) * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&c->d_seg_off, (size_t)(S + 1) * sizeof(uint32_t)) != cudaSuccess) return -1;
    size_t need_scan = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, need_scan, c->d_scnt, c->d_soff, (int)SHW + 1, c->st);
    if (need_scan > c->scan_cap) {
        if (c->d_scan_tmp) cudaFree(c->d_scan_tmp);
        if (cudaMalloc(&c->d_scan_tmp, need_scan) != cudaSuccess) return -1;
        c->scan_cap = need_scan;
    }
    c->s_cap = S;
    return 0;
}

static int ensure_out(EsimFastCtx* c, size_t n_ev, int begin_bit, int end_bit) {
    if (n_ev == 0) return 0;
    if (n_ev > c->out_cap) {
        size_t cap = std::max(n_ev, (size_t)1024 * 1024);
        if (c->d_out) cudaFree(c->d_out);
        if (c->d_sorted) cudaFree(c->d_sorted);
        if (cudaMalloc(&c->d_out, cap * sizeof(uint64_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&c->d_sorted, cap * sizeof(uint64_t)) != cudaSuccess) return -1;
        c->out_cap = cap;
    }
    size_t need_sort = 0;
    cub::DeviceRadixSort::SortKeys(nullptr, need_sort, c->d_out, c->d_sorted, (uint32_t)n_ev, begin_bit, end_bit, c->st);
    if (need_sort > c->sort_cap) {
        if (c->d_sort_tmp) cudaFree(c->d_sort_tmp);
        if (cudaMalloc(&c->d_sort_tmp, need_sort) != cudaSuccess) return -1;
        c->sort_cap = need_sort;
    }
    return 0;
}

extern "C" {

EsimFastCtx* esim_fast_create(int device, int W, int H, float ct_pos, float ct_neg, double knee) {
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    auto* c = new EsimFastCtx();
    std::memset(c, 0, sizeof(EsimFastCtx));
    c->W = W; c->H = H; c->HW = W * H;
    c->ct_pos = ct_pos; c->ct_neg = ct_neg; c->knee = knee;
    float h_lut[256];
    build_lin_log_lut(h_lut, knee);
    if (cudaMemcpyToSymbol(c_lut, h_lut, sizeof(h_lut)) != cudaSuccess) { delete c; return nullptr; }
    int lo_p, hi_p;
    cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
    cudaStreamCreateWithPriority(&c->st, cudaStreamNonBlocking, hi_p);
    cudaStreamCreateWithPriority(&c->st_cp, cudaStreamNonBlocking, hi_p);
    cudaEventCreateWithFlags(&c->ev_p1, cudaEventDisableTiming);
    cudaMalloc(&c->d_state_ref, (size_t)c->HW * sizeof(float));
    cudaMalloc(&c->d_state_dead, (size_t)c->HW);
    cudaMalloc(&c->d_zeros, sizeof(uint32_t));
    cudaHostAlloc(&c->h_seg_off, 65 * sizeof(uint32_t), cudaHostAllocDefault);
    cudaHostAlloc(&c->h_zeros, sizeof(uint32_t), cudaHostAllocDefault);
    return c;
}

void esim_fast_destroy(EsimFastCtx* c) {
    if (!c) return;
    if (c->d_frames) cudaFree(c->d_frames);
    if (c->d_ts) cudaFree(c->d_ts);
    if (c->d_t0_f) cudaFree(c->d_t0_f);
    if (c->d_dt_f) cudaFree(c->d_dt_f);
    if (c->d_state_ref) cudaFree(c->d_state_ref);
    if (c->d_state_dead) cudaFree(c->d_state_dead);
    if (c->d_sref) cudaFree(c->d_sref);
    if (c->d_scnt) cudaFree(c->d_scnt);
    if (c->d_soff) cudaFree(c->d_soff);
    if (c->d_zeros) cudaFree(c->d_zeros);
    if (c->d_seg_off) cudaFree(c->d_seg_off);
    if (c->d_scan_tmp) cudaFree(c->d_scan_tmp);
    if (c->d_out) cudaFree(c->d_out);
    if (c->d_sorted) cudaFree(c->d_sorted);
    if (c->d_sort_tmp) cudaFree(c->d_sort_tmp);
    if (c->d_hist) cudaFree(c->d_hist);
    if (c->h_seg_off) cudaFreeHost(c->h_seg_off);
    if (c->h_zeros) cudaFreeHost(c->h_zeros);
    if (c->h_pin_frames) cudaFreeHost(c->h_pin_frames);
    if (c->h_pin_out) cudaFreeHost(c->h_pin_out);
    if (c->ev_p1) cudaEventDestroy(c->ev_p1);
    if (c->st) cudaStreamDestroy(c->st);
    if (c->st_cp) cudaStreamDestroy(c->st_cp);
    delete c;
}

void esim_fast_reset(EsimFastCtx* c) {
    if (!c) return;
    c->has_state = 0;
    c->last_raw = 0;
    c->last_zeros = 0;
}

int esim_fast_upload_frames(EsimFastCtx* c, const uint8_t* h_frames, const int64_t* h_ts, int T, int pinned_stage) {
    size_t bytes = (size_t)T * c->HW;
    if (ensure_frames(c, bytes, T) != 0) return -1;
    std::vector<float> t0_f(T), dt_f(T);
    for (int k = 0; k < T - 1; ++k) {
        t0_f[k] = (float)h_ts[k];
        dt_f[k] = (float)(h_ts[k + 1] - h_ts[k]);
    }
    cudaMemcpyAsync(c->d_ts, h_ts, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, c->st);
    cudaMemcpyAsync(c->d_t0_f, t0_f.data(), (size_t)T * sizeof(float), cudaMemcpyHostToDevice, c->st);
    cudaMemcpyAsync(c->d_dt_f, dt_f.data(), (size_t)T * sizeof(float), cudaMemcpyHostToDevice, c->st);
    if (pinned_stage) {
        if (bytes > c->h_pin_cap) {
            if (c->h_pin_frames) cudaFreeHost(c->h_pin_frames);
            if (cudaHostAlloc(&c->h_pin_frames, bytes, cudaHostAllocDefault) != cudaSuccess) return -1;
            c->h_pin_cap = bytes;
        }
        std::memcpy(c->h_pin_frames, h_frames, bytes);
        cudaMemcpyAsync(c->d_frames, c->h_pin_frames, bytes, cudaMemcpyHostToDevice, c->st);
    } else {
        cudaMemcpyAsync(c->d_frames, h_frames, bytes, cudaMemcpyHostToDevice, c->st);
    }
    cudaStreamSynchronize(c->st);
    return 0;
}

int esim_fast_reserve(EsimFastCtx* c, size_t max_events, int T, int64_t max_ts) {
    int S = (c->HW >= 700000) ? 4 : 8;
    if (T - 1 < S) S = std::max(1, T - 1);
    if (ensure_slabs(c, S) != 0) return -1;
    int t_bits = bit_width_u64((uint64_t)std::max<int64_t>(max_ts, 1));
    if (ensure_out(c, max_events, 23, std::min(64, 23 + t_bits)) != 0) return -1;
    return 0;
}

int esim_fast_run_device(EsimFastCtx* c, int T, int64_t max_ts, int reset_state, int copy_pinned_h2d, int copy_d2h_pinned, uint64_t* out_count) {
    if (reset_state) c->has_state = 0;
    if (T < 2) { *out_count = 0; return 0; }
    int S = (c->HW >= 700000) ? 4 : 8;
    if (T - 1 < S) S = T - 1;
    if (ensure_slabs(c, S) != 0) return -1;
    int sbeg[65];
    sbeg[0] = 0;
    for (int s = 1; s < S; ++s) sbeg[s] = ((T - 1) * s) / S;
    sbeg[S] = T - 1;
    cudaMemcpyToSymbolAsync(c_slab_beg, sbeg, (S + 1) * sizeof(int), 0, cudaMemcpyHostToDevice, c->st);

    if (copy_pinned_h2d && c->h_pin_frames) {
        cudaMemcpyAsync(c->d_frames, c->h_pin_frames, (size_t)T * c->HW, cudaMemcpyHostToDevice, c->st);
    }

    size_t SHW = (size_t)S * c->HW;
    if ((c->HW % 4) == 0 && c->HW >= 100000) {
        int HW4 = c->HW >> 2;
        k_p1_u32<<<(HW4 + 255) / 256, 256, 0, c->st>>>(
            (const uint32_t*)c->d_frames, c->d_sref, c->d_scnt, c->d_state_ref, c->d_state_dead,
            c->has_state, S, c->HW, c->ct_neg, c->ct_pos);
    } else {
        k_p1_u8<<<(c->HW + 255) / 256, 256, 0, c->st>>>(
            c->d_frames, c->d_sref, c->d_scnt, c->d_state_ref, c->d_state_dead,
            c->has_state, S, c->HW, c->ct_neg, c->ct_pos);
    }
    cudaMemsetAsync(c->d_zeros, 0, sizeof(uint32_t), c->st);
    cub::DeviceScan::ExclusiveSum(c->d_scan_tmp, c->scan_cap, c->d_scnt, c->d_soff, (int)SHW + 1, c->st);
    k_extract_seg_offs<<<1, 64, 0, c->st>>>(c->d_soff, c->d_seg_off, S, c->HW);
    cudaEventRecord(c->ev_p1, c->st);
    cudaStreamWaitEvent(c->st_cp, c->ev_p1, 0);
    cudaMemcpyAsync(c->h_seg_off, c->d_seg_off, (size_t)(S + 1) * sizeof(uint32_t), cudaMemcpyDeviceToHost, c->st_cp);
    cudaStreamSynchronize(c->st_cp);

    uint32_t n_raw = c->h_seg_off[S];
    c->last_raw = n_raw;
    c->has_state = 1;
    if (n_raw == 0) {
        c->last_zeros = 0;
        *out_count = 0;
        cudaStreamSynchronize(c->st);
        return 0;
    }

    int t_bits = bit_width_u64((uint64_t)std::max<int64_t>(max_ts, 1));
    int begin_bit = 23;
    int end_bit = std::min(64, 23 + t_bits);
    if (ensure_out(c, n_raw, begin_bit, end_bit) != 0) return -1;

    dim3 g2d((c->HW + 255) / 256, S);
    k_p2_slab_emit<<<g2d, 256, 0, c->st>>>(
        c->d_frames, c->d_sref, c->d_soff, c->d_t0_f, c->d_dt_f,
        c->d_out, c->d_zeros, c->H, c->W, c->ct_neg, c->ct_pos);
    cub::DeviceRadixSort::SortKeys(c->d_sort_tmp, c->sort_cap, c->d_out, c->d_sorted, n_raw, begin_bit, end_bit, c->st);
    cudaMemcpyAsync(c->h_zeros, c->d_zeros, sizeof(uint32_t), cudaMemcpyDeviceToHost, c->st);
    if (copy_d2h_pinned) {
        if (n_raw > c->h_pin_out_cap) {
            if (c->h_pin_out) cudaFreeHost(c->h_pin_out);
            if (cudaHostAlloc(&c->h_pin_out, (size_t)n_raw * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess) return -1;
            c->h_pin_out_cap = n_raw;
        }
        cudaMemcpyAsync(c->h_pin_out, c->d_sorted, (size_t)n_raw * sizeof(uint64_t), cudaMemcpyDeviceToHost, c->st);
    }
    cudaStreamSynchronize(c->st);
    c->last_zeros = *c->h_zeros;
    *out_count = (uint64_t)(n_raw - c->last_zeros);
    return 0;
}

int esim_fast_run_host_pageable(EsimFastCtx* c, const uint8_t* h_frames, const int64_t* h_ts, int T, int reset_state, int copy_d2h, uint64_t* out_count) {
    size_t bytes = (size_t)T * c->HW;
    if (ensure_frames(c, bytes, T) != 0) return -1;
    std::vector<float> t0_f(T), dt_f(T);
    for (int k = 0; k < T - 1; ++k) {
        t0_f[k] = (float)h_ts[k];
        dt_f[k] = (float)(h_ts[k + 1] - h_ts[k]);
    }
    cudaMemcpyAsync(c->d_ts, h_ts, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, c->st);
    cudaMemcpyAsync(c->d_t0_f, t0_f.data(), (size_t)T * sizeof(float), cudaMemcpyHostToDevice, c->st);
    cudaMemcpyAsync(c->d_dt_f, dt_f.data(), (size_t)T * sizeof(float), cudaMemcpyHostToDevice, c->st);
    cudaMemcpyAsync(c->d_frames, h_frames, bytes, cudaMemcpyHostToDevice, c->st);
    return esim_fast_run_device(c, T, h_ts[T - 1], reset_state, 0, copy_d2h, out_count);
}

int esim_fast_run_tensor(EsimFastCtx* c, int T, int64_t t_begin, int64_t bin_ns, int nbins, int reset_state, int copy_pinned_h2d, uint64_t* out_sum) {
    if (reset_state) c->has_state = 0;
    if (T < 2) { if (out_sum) *out_sum = 0; return 0; }
    int S = (c->HW >= 700000) ? 4 : 8;
    if (T - 1 < S) S = T - 1;
    if (ensure_slabs(c, S) != 0) return -1;
    size_t hist_elems = (size_t)nbins * 2 * c->HW;
    if (hist_elems > c->hist_cap) {
        if (c->d_hist) cudaFree(c->d_hist);
        if (cudaMalloc(&c->d_hist, hist_elems * sizeof(uint32_t)) != cudaSuccess) return -1;
        c->hist_cap = hist_elems;
    }
    int sbeg[65];
    sbeg[0] = 0;
    for (int s = 1; s < S; ++s) sbeg[s] = ((T - 1) * s) / S;
    sbeg[S] = T - 1;
    cudaMemcpyToSymbolAsync(c_slab_beg, sbeg, (S + 1) * sizeof(int), 0, cudaMemcpyHostToDevice, c->st);
    if (copy_pinned_h2d && c->h_pin_frames) {
        cudaMemcpyAsync(c->d_frames, c->h_pin_frames, (size_t)T * c->HW, cudaMemcpyHostToDevice, c->st);
    }
    cudaMemsetAsync(c->d_hist, 0, hist_elems * sizeof(uint32_t), c->st);
    if ((c->HW % 4) == 0 && c->HW >= 100000) {
        int HW4 = c->HW >> 2;
        k_p1_u32<<<(HW4 + 255) / 256, 256, 0, c->st>>>(
            (const uint32_t*)c->d_frames, c->d_sref, c->d_scnt, c->d_state_ref, c->d_state_dead,
            c->has_state, S, c->HW, c->ct_neg, c->ct_pos);
    } else {
        k_p1_u8<<<(c->HW + 255) / 256, 256, 0, c->st>>>(
            c->d_frames, c->d_sref, c->d_scnt, c->d_state_ref, c->d_state_dead,
            c->has_state, S, c->HW, c->ct_neg, c->ct_pos);
    }
    dim3 g2d((c->HW + 255) / 256, S);
    k_direct_tensor_slab<<<g2d, 256, 0, c->st>>>(
        c->d_frames, c->d_sref, c->d_scnt, c->d_ts, c->d_t0_f, c->d_dt_f,
        c->d_hist, c->HW, S, c->ct_neg, c->ct_pos, t_begin, bin_ns, nbins);
    cudaStreamSynchronize(c->st);
    c->has_state = 1;
    if (out_sum) {
        std::vector<uint32_t> h(hist_elems);
        cudaMemcpy(h.data(), c->d_hist, hist_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        uint64_t sum = 0;
        for (uint32_t v : h) sum += v;
        *out_sum = sum;
    }
    return 0;
}

int esim_fast_download_events(EsimFastCtx* c, uint64_t* dst, uint64_t max_count) {
    uint64_t n = (uint64_t)(c->last_raw - c->last_zeros);
    if (n > max_count) return -1;
    if (n == 0) return 0;
    if (cudaMemcpy(dst, c->d_sorted + c->last_zeros, n * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    return 0;
}

int esim_fast_download_tensor(EsimFastCtx* c, uint32_t* dst, size_t elems) {
    if (elems > c->hist_cap) return -1;
    if (cudaMemcpy(dst, c->d_hist, elems * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    return 0;
}

}
