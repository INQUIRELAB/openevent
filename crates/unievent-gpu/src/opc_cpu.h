#include <cstdint>
#include <cmath>
#include <algorithm>
#include <type_traits>
#include <vector>
#include <omp.h>
typedef uint16_t u16;
typedef uint32_t u32;
typedef int64_t i64;
typedef unsigned long long u64;
#define IMAX INT64_MAX
#define IMIN INT64_MIN
using std::min;
using std::max;
using std::floor;
using std::exp;

struct S1 { i64 th, y, tl, vb; };
struct S2 { i64 wraps, ct, g; int reset, pad; };
struct Ent { i64 base, loops, low, y, vb, tl, th; int hv, g; };

static inline S1 op1(const S1 &a, const S1 &b) { return {max(a.th, b.th), max(a.y, b.y), max(a.tl, b.tl), max(a.vb, b.vb)}; }
static inline S2 op2(const S2 &a, const S2 &b) { return {a.wraps + b.wraps, max(a.ct, b.ct), b.reset ? b.g : a.g + b.g, a.reset | b.reset, 0}; }

template <class T, class U> static inline void opc_add(T &a, U v) {
    T d = (T)v;
    if constexpr (std::is_integral_v<T>) __atomic_fetch_add(&a, d, __ATOMIC_RELAXED);
    else {
        T o, n;
        __atomic_load(&a, &o, __ATOMIC_RELAXED);
        do { n = o + d; } while (!__atomic_compare_exchange(&a, &o, &n, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    }
}
template <class T, class U> static inline void opc_max(T &a, U v) {
    T d = (T)v, o = __atomic_load_n(&a, __ATOMIC_RELAXED);
    while (d > o && !__atomic_compare_exchange_n(&a, &o, d, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}
template <class T, class U> static inline void opc_min(T &a, U v) {
    T d = (T)v, o = __atomic_load_n(&a, __ATOMIC_RELAXED);
    while (d < o && !__atomic_compare_exchange_n(&a, &o, d, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}
#define ADD(a, v) opc_add((a), (v))
#define MAX64(a, v) opc_max((a), (i64)(v))
#define MIN64(a, v) opc_min((a), (i64)(v))
#define atomicAdd(p, v) opc_add(*(p), (v))
static inline i64 wmin(i64 v) { return v; }
static inline i64 wmax(i64 v) { return v; }
static inline u64 wsum(u64 v) { return v; }
#define LANE0 1

#define TY(i) ((u32)w[i] >> 12)
#define CC(i) ((u32)w[i] & 0xFFFu)

struct Idx { const u16 *w; i64 n, nseg, f0; int seg, H, W; Ent *ent; };

extern "C" void c_index(const u16 *w, i64 n, int seg, int H, int W, Ent *ent, i64 *f0out) {
    i64 nseg = (n + seg - 1) / seg;
    std::vector<S1> s1(nseg);
    std::vector<i64> fs(nseg, IMAX);
#pragma omp parallel for schedule(static)
    for (i64 j = 0; j < nseg; ++j) {
        S1 v = {-1, -1, -1, -1};
        i64 a = j * seg, b = min(a + seg, n);
        for (i64 i = a; i < b; ++i) {
            u32 t = TY(i);
            if (t <= 1) v.y = i;
            else if (t == 6) v.tl = i;
            else if (t == 3) v.vb = i;
            else if (t == 8) { v.th = i; if (fs[j] == IMAX) fs[j] = i; }
        }
        s1[j] = v;
    }
    i64 f0 = IMAX;
    for (i64 j = 0; j < nseg; ++j) if (fs[j] != IMAX) { f0 = fs[j]; break; }
    std::vector<S1> e1(nseg);
    S1 acc = {-1, -1, -1, -1};
    for (i64 j = 0; j < nseg; ++j) { e1[j] = acc; acc = op1(acc, s1[j]); }
    std::vector<S2> s2(nseg);
#pragma omp parallel for schedule(static)
    for (i64 j = 0; j < nseg; ++j) {
        S1 e = e1[j];
        if (e.y < f0) e.y = -1;
        if (e.tl < f0) e.tl = -1;
        if (e.vb < f0) e.vb = -1;
        S2 o = {0, -1, 0, 0, 0};
        int prev = e.th >= 0 ? (int)CC(e.th) : f0 < n ? max((int)CC(f0) - 1, 0) : 0;
        ent[j] = {0, 0, 0, e.y, e.vb, e.tl, e.th, prev, 0};
        bool row = e.y >= 0 && TY(e.y) == 0 && CC(e.y) < (u32)H;
        i64 a = max(j * seg, f0), b = min(j * seg + seg, n);
        for (i64 i = a; i < b; ++i) {
            u32 t = TY(i);
            if (t <= 1) row = t == 0 && CC(i) < (u32)H;
            else if (t == 3) { o.reset = 1; o.g = 0; }
            else if (t == 4) { if (i + 2 < n && TY(i + 1) == 4 && TY(i + 2) == 5 && row) ++o.g; }
            else if (t == 8) {
                int hv = (int)CC(i);
                o.wraps += prev >= hv + 2048;
                if (hv != prev) o.ct = i;
                prev = hv;
            }
        }
        s2[j] = o;
    }
    S2 x = {0, -1, 0, 0, 0};
    i64 shift = f0 < n ? (i64)max((int)CC(f0) - 1, 0) << 12 : 0;
    for (i64 j = 0; j < nseg; ++j) {
        Ent &e = ent[j];
        e.loops = x.wraps;
        e.base = e.th >= 0 ? ((x.wraps << 24) | ((i64)CC(e.th) << 12)) - shift : 0;
        e.low = e.tl >= 0 && e.tl > x.ct ? (i64)CC(e.tl) : 0;
        e.g = x.reset ? (int)x.g : 0;
        x = op2(x, s2[j]);
    }
    *f0out = f0;
}

template <class F>
static inline void c_decode(const Idx &k, i64 j, F &&emit) {
    const u16 *w = k.w;
    const Ent &e = k.ent[j];
    i64 f0 = k.f0;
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
        u32 v = w[i], t = v >> 12, c = v & 0xFFFu;
        switch (t) {
        case 0: case 1: row = t == 0 && c < (u32)k.H; yv = c; break;
        case 2: if (row) emit((int)(c & 0x7FF), (int)yv, (int)((c >> 11) & 1), base + low); break;
        case 3: hasvb = true; vbc = c; g = 0; break;
        case 4:
            if (i + 2 < k.n && TY(i + 1) == 4 && TY(i + 2) == 5 && row) {
                int bx = (int)(vbc & 0x7FF) + 32 * g;
                ++g;
                if (hasvb && bx + 32 <= k.W) {
                    u32 m = c | (CC(i + 1) << 12) | ((CC(i + 2) & 0xFFu) << 24);
                    int p = (int)((vbc >> 11) & 1);
                    i64 tt = base + low;
                    while (m) { int bit = __builtin_ctz(m); m &= m - 1; emit(bx + bit, (int)yv, p, tt); }
                }
            }
            break;
        case 6: low = c; break;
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
