typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;

struct P {
    double pos_thres, neg_thres, cutoff_hz, leak_rate_hz, leak_jitter, shot_rate, lin_log_dn, tau;
    i64 refractory_us;
    u64 seed;
    int w, h, n, has_tau;
};

struct S {
    double ta, dt, num, of;
    u64 index;
};

struct Ev {
    unsigned short x, y;
    short p, pad;
    i64 t;
};

struct St {
    u64 on, off, dropped, leak, shot;
};

#define I64_MIN (-9223372036854775807LL - 1)
#define SHOT_DARK_RATIO 0.25
#define PI_D 3.141592653589793

__device__ __forceinline__ u64 splitmix(u64 z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ double draw(u64 seed, u64 pixel, u64 step, u64 k) {
    u64 r = splitmix(seed ^ splitmix(pixel ^ splitmix((step * 0x1000000001b3ULL) ^ k)));
    return ((double)(r >> 11) + 0.5) / 9007199254740992.0;
}

__device__ __forceinline__ double normal(u64 seed, u64 pixel, u64 k) {
    double u = draw(seed, pixel, 0xFFFFFFFFFFFFFFFFULL, k), v = draw(seed, pixel, 0xFFFFFFFFFFFFFFFFULL, k + 1);
    return sqrt(-2.0 * log(u)) * cos(2.0 * PI_D * v);
}

__device__ __forceinline__ double lin_log(const double* lut, double dn, double knee) {
    if (dn >= 0.0 && dn <= 255.0 && dn == floor(dn)) return lut[(int)dn];
    if (knee <= 0.0) return log(fmax(dn, 1e-9));
    double y = dn <= knee ? dn * log(knee) / knee : log(dn);
    return round(y * 1e8) / 1e8;
}

__device__ __forceinline__ u64 rotl17(u64 v) { return (v << 17) | (v >> 47); }

struct In {
    double dn, lb, drift;
};

__device__ __forceinline__ In input_at(const P& p, const double* lut, double d0, double d1, double leak, double on, u64 pixel, double la, const S& s) {
    In r;
    r.dn = d0 + (d1 - d0) * s.num / s.of;
    double target = lin_log(lut, r.dn, p.lin_log_dn);
    if (p.has_tau) {
        double inten = (r.dn + 20.0) / 275.0;
        double eps = fmin(inten * s.dt * 1e-6 / p.tau, 1.0);
        r.lb = la + eps * (target - la);
    } else {
        r.lb = target;
    }
    if (p.leak_rate_hz > 0.0) {
        double jitter = 1.0 - p.leak_jitter * normal(p.seed ^ rotl17(s.index), pixel, 11);
        r.drift = s.dt * 1e-6 * leak * jitter * on;
    } else {
        r.drift = 0.0;
    }
    return r;
}

struct Sink {
    int mode;
    Ev* out;
    u64 pos, cap;
    float* hist;
    i64 t_begin, bin_us;
    int nbins;
    unsigned char* evt;
    __device__ __forceinline__ void emit(const P& p, unsigned short x, unsigned short y, bool on, i64 t) {
        if (mode == 1 && pos < cap) {
            Ev e;
            e.x = x; e.y = y; e.p = on ? 1 : 0; e.pad = 0; e.t = t;
            out[pos] = e;
        } else if (mode == 2) {
            i64 d = t - t_begin;
            if (d >= 0) {
                i64 b = d / bin_us;
                if (b < nbins) atomicAdd(&hist[(((size_t)b * 2 + (on ? 1 : 0)) * p.h + y) * p.w + x], 1.0f);
            }
        }
        pos++;
    }
};

__device__ __forceinline__ void shot(const P& p, double on_i, double off_i, u64 pixel, unsigned short x, unsigned short y, double dn, double lb, const S& s, double& b, Sink& k, St& st) {
    if (p.shot_rate <= 0.0) return;
    double inten = (dn + 20.0) / 275.0;
    double r = 0.5 * p.shot_rate * s.dt * 1e-6 * ((SHOT_DARK_RATIO - 1.0) * inten + 1.0);
    double p_on = r * p.pos_thres / on_i, p_off = r * p.neg_thres / off_i;
    double u = draw(p.seed, pixel, s.index, 7);
    i64 t = (i64)floor(s.ta + s.dt);
    if (u > 1.0 - p_on) { k.emit(p, x, y, true, t); st.on++; st.shot++; b = lb; }
    if (u < p_off) { k.emit(p, x, y, false, t); st.off++; st.shot++; b = lb; }
}

__device__ void warp_stats(St st, St* g) {
    for (int o = 16; o > 0; o >>= 1) {
        st.on += __shfl_down_sync(0xffffffff, st.on, o);
        st.off += __shfl_down_sync(0xffffffff, st.off, o);
        st.dropped += __shfl_down_sync(0xffffffff, st.dropped, o);
        st.leak += __shfl_down_sync(0xffffffff, st.leak, o);
        st.shot += __shfl_down_sync(0xffffffff, st.shot, o);
    }
    if ((threadIdx.x & 31) == 0 && (st.on | st.off | st.dropped | st.leak | st.shot)) {
        atomicAdd(&g->on, st.on); atomicAdd(&g->off, st.off); atomicAdd(&g->dropped, st.dropped);
        atomicAdd(&g->leak, st.leak); atomicAdd(&g->shot, st.shot);
    }
}

extern "C" __global__ void k_init(P p, const double* lut, const unsigned char* gray, double* base, double* lp, double* dn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    double l = lut[gray[i]];
    base[i] = l; lp[i] = l; dn[i] = (double)gray[i];
}

extern "C" __global__ void k_esim(P p, const double* lut, const unsigned char* gray, double* base, double* lp, double* dn, i64* lastv,
                                  const double* onv, const double* offv, const double* leakv, double t0, double span, u64 index0, int m,
                                  int mode, u32* counts, const u32* offs, const u64* runp, u64 cap, Ev* out, float* hist, i64 t_begin, i64 bin_us, int nbins, St* gst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    St st = {0, 0, 0, 0, 0};
    if (i < p.n) {
        u64 pixel = (u64)i;
        unsigned short x = (unsigned short)(i % p.w), y = (unsigned short)(i / p.w);
        double b = base[i], l = lp[i];
        i64 last = lastv[i];
        double d0 = dn[i], d1 = (double)gray[i], lk = leakv[i], on_i = onv[i], off_i = offv[i];
        Sink k;
        k.mode = mode; k.out = out; k.cap = cap; k.pos = mode == 1 ? *runp + (u64)offs[i] : 0; k.hist = hist; k.t_begin = t_begin; k.bin_us = bin_us; k.nbins = nbins;
        for (int s = 0; s < m; s++) {
            S sp;
            sp.ta = t0 + span * (double)s; sp.dt = span; sp.index = index0 + (u64)s; sp.num = (double)s + 1.0; sp.of = (double)m;
            double la = l;
            In r = input_at(p, lut, d0, d1, lk, on_i, pixel, la, sp);
            l = r.lb;
            double end = r.lb + r.drift;
            double slope = end - la;
            for (;;) {
                double c;
                bool on;
                if (end - b >= on_i) { c = b + on_i; on = true; }
                else if (b - end >= off_i) { c = b - off_i; on = false; }
                else break;
                double fr = slope != 0.0 ? fmin(fmax((c - la) / slope, 0.0), 1.0) : 0.0;
                i64 t = (i64)floor(sp.ta + fr * sp.dt);
                bool rel = p.refractory_us == 0 || last == I64_MIN || t - last >= p.refractory_us;
                if (!rel) { st.dropped++; b = c; continue; }
                if (on && r.lb - b < on_i) st.leak++;
                b = c;
                last = t;
                k.emit(p, x, y, on, t);
                if (on) st.on++; else st.off++;
            }
            b -= r.drift;
            shot(p, on_i, off_i, pixel, x, y, r.dn, r.lb, sp, b, k, st);
        }
        if (mode == 0) {
            counts[i] = (u32)k.pos;
        } else {
            base[i] = b; lp[i] = l; dn[i] = d1; lastv[i] = last;
        }
    }
    if (mode != 0) warp_stats(st, gst);
}

extern "C" __global__ void k_slots(P p, const double* lut, const unsigned char* gray, const double* base, const double* lp, const double* dn,
                                   const double* onv, const double* offv, const double* leakv, S s, u64* slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = 0;
    if (i < p.n) {
        In r = input_at(p, lut, dn[i], (double)gray[i], leakv[i], onv[i], (u64)i, lp[i], s);
        double diff = r.lb - (base[i] - r.drift);
        n = diff > 0.0 ? (u64)floor(diff / onv[i]) : (u64)floor(-diff / offv[i]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        u64 v = __shfl_down_sync(0xffffffff, n, o);
        n = v > n ? v : n;
    }
    if ((threadIdx.x & 31) == 0 && n) atomicMax(slots, n);
}

extern "C" __global__ void k_v2e(P p, const double* lut, const unsigned char* gray, double* base, double* lp, double* dn, i64* lastv,
                                 const double* onv, const double* offv, const double* leakv, S s, const u64* slotp,
                                 int mode, u32* counts, const u32* offs, const u64* runp, u64 cap, Ev* out, float* hist, i64 t_begin, i64 bin_us, int nbins, St* gst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    St st = {0, 0, 0, 0, 0};
    if (i < p.n) {
        u64 slots = *slotp;
        u64 pixel = (u64)i;
        unsigned short x = (unsigned short)(i % p.w), y = (unsigned short)(i / p.w);
        double on_i = onv[i], off_i = offv[i];
        double b0 = base[i];
        i64 last = lastv[i];
        In r = input_at(p, lut, dn[i], (double)gray[i], leakv[i], on_i, pixel, lp[i], s);
        double leaked = b0 - r.drift;
        double diff = r.lb - leaked;
        bool on = diff > 0.0;
        u64 n = on ? (u64)floor(diff / on_i) : (u64)floor(-diff / off_i);
        bool filter = slots > 0 && (double)p.refractory_us > s.dt / (double)slots;
        Sink k;
        k.mode = mode; k.out = out; k.cap = cap; k.pos = mode == 1 ? *runp + (u64)offs[i] : 0; k.hist = hist; k.t_begin = t_begin; k.bin_us = bin_us; k.nbins = nbins;
        u64 fired = 0;
        for (u64 j = 0; j < n; j++) {
            double tf = j + 1 == slots ? s.ta + s.dt : s.ta + s.dt * (double)(j + 1) / (double)slots;
            i64 t = (i64)floor(tf);
            if (filter) {
                i64 lm = last > 0 ? last : 0;
                if (t - lm <= p.refractory_us) { st.dropped++; continue; }
                last = t;
            }
            fired++;
            if (on && r.lb - b0 < (double)fired * on_i) st.leak++;
            k.emit(p, x, y, on, t);
            if (on) st.on++; else st.off++;
        }
        double b = on ? leaked + (double)fired * on_i : leaked - (double)fired * off_i;
        shot(p, on_i, off_i, pixel, x, y, r.dn, r.lb, s, b, k, st);
        if (mode == 0) {
            counts[i] = (u32)k.pos;
        } else {
            base[i] = b; lp[i] = r.lb; lastv[i] = last;
            if (s.num == s.of) dn[i] = (double)gray[i];
        }
    }
    if (mode != 0) warp_stats(st, gst);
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

extern "C" __global__ void k_acc(const u32* total, u64* runp, u64* frame_totals, int k) {
    frame_totals[k] += *total;
    *runp += *total;
}

extern "C" __global__ void k_zero(u64* p) {
    *p = 0;
}
