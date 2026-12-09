typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;
#define IMAX 9223372036854775807LL
#define IMIN (-IMAX - 1LL)

#define TY(i) ((u32)w[i] >> 12)
#define CC(i) ((u32)w[i] & 0xFFFu)

struct VW {
    const u16 *__restrict__ p;
    const uint4 *__restrict__ q;
    long long n8, blk;
    uint4 v;
    __device__ __forceinline__ VW(const u16 *p_, long long n) : p(p_), q((const uint4 *)p_), n8(((unsigned long long)p_ & 15ull) ? 0 : n >> 3), blk(-1) {}
    __device__ __forceinline__ unsigned int operator[](long long i) {
        long long bi = i >> 3;
        if (bi >= n8) return p[i];
        if (bi != blk) { blk = bi; v = __ldg(q + bi); }
        int k = (int)(i & 7);
        unsigned int x = k < 4 ? (k < 2 ? v.x : v.y) : (k < 6 ? v.z : v.w);
        return (k & 1) ? x >> 16 : x & 0xFFFFu;
    }
};

struct Ent { i64 base, loops, low, y, vb, tl, th; int hv, g; };

__device__ __forceinline__ Ent evt3_none() { return {0, 0, 0, -1, -1, -1, -1, 0, 0}; }

__device__ __forceinline__ void evt3_resolve(const u16 *w, i64 n, i64 f0, Ent &e, i64 wraps, i64 ct, int reset, i64 g) {
    i64 shift = f0 < n ? (i64)max((int)CC(f0) - 1, 0) << 12 : 0;
    e.loops = wraps;
    e.base = e.th >= 0 ? ((wraps << 24) | ((i64)CC(e.th) << 12)) - shift : 0;
    e.low = e.tl >= 0 && e.tl > ct ? (i64)CC(e.tl) : 0;
    e.g = reset ? (int)g : 0;
}

template <class K>
__device__ __forceinline__ Ent evt3_entry(const K &k, i64 j, i64 &f0) {
    f0 = k.fmt == 1 ? 0 : k.info->f0;
    return k.fmt == 0 ? k.ent[j] : evt3_none();
}

template <class K, class F, class V>
__device__ __forceinline__ void evt3_walk_vec(const K &k, const Ent &e, i64 j, i64 f0, F &&emit, V &&emit_vec) {
    if (k.fmt == 1) {
        const uint2 *r = (const uint2 *)k.w;
        i64 a = j * k.seg, b = min(a + k.seg, k.n);
        for (i64 i = a; i < b; ++i) {
            uint2 q = r[i];
            int d = (int)q.y;
            emit(d & 0x3FFF, (d >> 14) & 0x3FFF, (d >> 28) & 0xF, (i64)q.x);
        }
        return;
    }
    VW w(k.w, k.n);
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
        u32 t = TY(i), c = CC(i);
        switch (t) {
        case 0: case 1:
            row = t == 0 && c < (u32)k.H; yv = c; break;
        case 2:
            if (row) emit((int)(c & 0x7FF), (int)yv, (int)((c >> 11) & 1), base + low);
            break;
        case 3:
            hasvb = true; vbc = c; g = 0; break;
        case 4:
            if (i + 2 < k.n && TY(i + 1) == 4 && TY(i + 2) == 5 && row) {
                int bx = (int)(vbc & 0x7FF) + 32 * g;
                ++g;
                if (hasvb && bx + 32 <= k.W)
                    emit_vec(bx, (int)yv, (int)((vbc >> 11) & 1), base + low, c | (CC(i + 1) << 12) | ((CC(i + 2) & 0xFF) << 24));
            }
            break;
        case 6:
            low = c; break;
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

template <class K, class F>
__device__ __forceinline__ void evt3_walk(const K &k, const Ent &e, i64 j, i64 f0, F &&emit) {
    evt3_walk_vec(k, e, j, f0, emit, [&](int bx, int y, int p, i64 t, u32 m) {
        while (m) {
            int bit = __ffs(m) - 1;
            m &= m - 1;
            emit(bx + bit, y, p, t);
        }
    });
}

template <class K, class F>
__device__ __forceinline__ void evt3_segment(const K &k, i64 j, F &&emit) {
    i64 f0;
    Ent e = evt3_entry(k, j, f0);
    evt3_walk(k, e, j, f0, emit);
}

