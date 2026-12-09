typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef BLOCK
#define BLOCK 65536
#endif
#ifndef SCALE
#define SCALE 11
#endif
#define SLOTS (1 << SCALE)
#define KEEP (SLOTS / 2 - 1)
#define ESC 4095
#define HEAD 40
#define DIRE 16
#define PHEAD 28
#ifndef GROUPS
#define GROUPS 4
#endif
#define MAXD 10

enum { RAW, CONST_, ANS, BITMAP, SPLIT };

__device__ __forceinline__ u32 ld16(const u8 *p) { return (u32)p[0] | ((u32)p[1] << 8); }
__device__ __forceinline__ u32 ld32(const u8 *p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ u64 ld64(const u8 *p) { return (u64)ld32(p) | ((u64)ld32(p + 4) << 32); }
__device__ __forceinline__ u16 unzz(u16 z) { return (u16)((z >> 1) ^ (u16)(-(int)(z & 1))); }

struct Desc { u32 at, len, n, out; };

__device__ bool varint(const u8 *&p, const u8 *e, u32 &v)
{
    u32 r = 0, s = 0;
    while (p < e && s < 28) {
        u8 b = *p++;
        r |= (u32)(b & 127) << s;
        if (!(b & 128)) { v = r; return true; }
        s += 7;
    }
    return false;
}

__device__ bool plane(const u8 *in, u32 length, u16 *out, u32 n, int lane, u32 gmask, u32 *table, u16 *symbols, u16 *cum)
{
    if (length == 0) return false;
    u32 split = 0;
    const u8 *low = 0;
    if (in[0] == SPLIT) {
        split = in[1];
        if (length < 3 || (split != 1 && split != 2 && split != 4)) return false;
        u32 per = 8 / split, packed = (n + per - 1) / per;
        if (length <= 2 + packed) return false;
        low = in + length - packed;
        in += 2;
        length -= 2 + packed;
    }
    u8 kind = in[0];
    if (kind == CONST_) {
        if (length != 3) return false;
        u16 v = (u16)ld16(in + 1);
        for (u32 i = lane; i < n; i += 16) out[i] = v;
    } else if (kind == RAW) {
        if (n && (length < 2 || (in[1] != 1 && in[1] != 2) || length != 2u + n * in[1])) return false;
        if (!n && length != 1) return false;
        if (n && in[1] == 2) for (u32 i = lane; i < n; i += 16) out[i] = (u16)ld16(in + 2 + 2 * i);
        else for (u32 i = lane; i < n; i += 16) out[i] = in[2 + i];
    } else if (kind == BITMAP) {
        if (length != (n + 7) / 8 + 1) return false;
        for (u32 i = lane; i < n; i += 16) out[i] = (in[1 + i / 8] >> (i & 7)) & 1;
    } else if (kind == ANS) {
        u32 book = ld16(in + 1), e3 = ld16(in + 3), entries = e3 & 32767, wide = e3 >> 15;
        u32 nw = ld16(in + 5), ne = ld16(in + 7);
        if (entries < 2 || entries > KEEP + 1 || length != 9 + book + 64 + 2 * (nw + ne) + 2) return false;
        int bad = 0;
        if (lane == 0) {
            const u8 *p = in + 9, *e = in + 9 + book;
            int prev = -1;
            u32 sum = 0;
            for (u32 j = 0; j < entries && !bad; ++j) {
                u32 d;
                if (!varint(p, e, d)) bad = 1;
                prev = prev + 1 + (int)d;
                symbols[j] = (u16)prev;
            }
            for (u32 j = 0; j < entries && !bad; ++j) {
                u32 f;
                if (j + 1 < entries) { if (!varint(p, e, f)) bad = 1; ++f; if (f >= SLOTS - sum) bad = 1; }
                else f = SLOTS - sum;
                cum[j] = (u16)sum;
                sum += f;
            }
            cum[entries] = SLOTS;
            if (p != e) bad = 1;
        }
        bad = __shfl_sync(gmask, bad, 0, 16);
        if (bad) return false;
        __syncwarp(gmask);
        for (u32 s = lane; s < SLOTS; s += 16) {
            u32 lo = 0, hi = entries;
            while (hi - lo > 1) { u32 m = (lo + hi) / 2; if (cum[m] <= s) lo = m; else hi = m; }
            u32 f = cum[lo + 1] - cum[lo];
            table[s] = (lo << 16) | (s - cum[lo]);
            (void)f;
        }
        __syncwarp(gmask);
        u32 escape = wide ? 65535u : (u32)ESC;
        u32 has_escape = ne > 0;
        const u8 *head = in + 9 + book, *word = head + 64, *lit = word + 2 * nw;
        u32 v = ld32(head + 4 * lane), wpos = 0, lpos = 0;
        u32 below = (1u << lane) - 1;
        for (u32 i = 0; i < n; i += 16) {
            u32 idx = i + lane;
            bool act = idx < n;
            u32 item = table[v & (SLOTS - 1)];
            u32 lo = item >> 16;
            u32 sym = symbols[lo];
            if (has_escape) {
                u32 m = (__ballot_sync(gmask, act && sym == escape) >> (threadIdx.x & 16)) & 0xffff;
                if (act && sym == escape) sym = ld16(lit + 2 * (lpos + __popc(m & below)));
                lpos += __popc(m);
            }
            if (act) {
                out[idx] = (u16)sym;
                u32 f = (u32)cum[lo + 1] - cum[lo];
                v = f * (v >> SCALE) + (item & 0xffff);
            }
            bool need = act && v < 65536u;
            u32 m = (__ballot_sync(gmask, need) >> (threadIdx.x & 16)) & 0xffff;
            if (need) v = (v << 16) | ld16(word + 2 * (wpos + __popc(m & below)));
            wpos += __popc(m);
        }
        u32 okv = __all_sync(gmask, v == 65536u);
        if (!okv || wpos != nw || lpos != ne) return false;
    } else return false;
    if (split) {
        __syncwarp(gmask);
        u32 per = 8 / split, mask = (1u << split) - 1;
        for (u32 i = lane; i < n; i += 16)
            out[i] = (u16)((out[i] << split) | ((low[i / per] >> ((i % per) * split)) & mask));
    }
    return true;
}

template <typename T, typename Op>
__device__ __forceinline__ T wscan(T v, Op op, int lane)
{
    for (int d = 1; d < 32; d <<= 1) {
        T o = __shfl_up_sync(0xffffffffu, v, d);
        if (lane >= d) v = op(o, v);
    }
    return v;
}

__device__ void seg_add(u16 *a, const u16 *vals, u32 n, int lane, int kind, const u16 *dt, const u16 *ys, bool zig)
{
    u32 carry = 0;
    for (u32 i0 = 0; i0 < n; i0 += 32) {
        u32 i = i0 + lane;
        bool act = i < n;
        u32 v = act ? (zig ? unzz(vals[i]) : vals[i]) : 0;
        u32 f = 0;
        if (act) {
            if (kind == 1) f = dt[i] != 0;
            else if (kind == 2) f = i == 0 ? ys[0] != 0 : ys[i] != ys[i - 1];
        }
        u32 pk = (f << 31) | (v & 0xffff);
        u32 r = wscan(pk, [](u32 x, u32 y) { return (y >> 31) ? y : ((x & 0x80000000u) | ((x + y) & 0xffff)); }, lane);
        u32 out = (r >> 31) ? (r & 0xffff) : ((r + carry) & 0xffff);
        if (act) a[i] = (u16)out;
        carry = __shfl_sync(0xffffffffu, out, 31);
    }
}

__device__ void xor_scan(u16 *a, u32 n, int lane)
{
    u32 carry = 0;
    for (u32 i0 = 0; i0 < n; i0 += 32) {
        u32 i = i0 + lane;
        u32 v = i < n ? a[i] : 0;
        v = wscan(v, [](u32 x, u32 y) { return x ^ y; }, lane) ^ carry;
        if (i < n) a[i] = (u16)v;
        carry = __shfl_sync(0xffffffffu, v, 31);
    }
}

extern "C" __global__ void oes2_decode(const u8 *wire, u64 size, u64 nevents, u64 nb, u16 *scratch, u64 *out, int *status, u64 b_first)
{
    extern __shared__ u32 smem[];
    u32 *tables = smem;
    u16 *syms = (u16 *)(tables + GROUPS * SLOTS);
    u16 *cums = syms + GROUPS * (KEEP + 1);
    u16 *last = cums + GROUPS * (KEEP + 2);
    __shared__ Desc desc[MAXD];
    __shared__ u32 nd, ok, nbig, pm, xm, ym, joint, pcnt[6], poff[6], kind, bigat;
    __shared__ u64 t0;
    u64 b = b_first + blockIdx.x;
    if (b >= nb) return;
    u64 at = ld64(wire + HEAD + DIRE * b);
    u64 end = b + 1 == nb ? size : ld64(wire + HEAD + DIRE * (b + 1));
    const u8 *pk = wire + at;
    u32 length = (u32)(end - at);
    u32 n = (u32)min((u64)BLOCK, nevents - b * BLOCK);
    u16 *T = scratch + (u64)blockIdx.x * 5 * BLOCK, *X = T + BLOCK, *Y = X + BLOCK, *P = Y + BLOCK, *S = P + BLOCK;
    u64 *o = out + 2 * b * BLOCK;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) {
        ok = length >= 4 && ld16(pk) + 1 == n;
        kind = pk[2];
        nd = 0;
        if (ok && kind == 1) {
            ok = length >= PHEAD;
            xm = pk[3] & 3; ym = (pk[3] >> 2) & 3; joint = pk[3] >> 4;
            t0 = ld64(pk + 4);
            u32 a = PHEAD;
            for (int j = 0; j < 4 && ok; ++j) {
                u32 len = ld32(pk + 12 + 4 * j);
                if (len > length - a) { ok = 0; break; }
                const u8 *q = pk + a, *qe = q + len;
                u16 *dst = j == 0 ? T : j == 1 ? X : j == 2 ? Y : P;
                if (j == 0) {
                    u32 nbg;
                    if (!varint(q, qe, nbg) || nbg > n || (u32)(qe - q) < 8 * nbg) { ok = 0; break; }
                    nbig = nbg; bigat = (u32)(q - pk);
                    q += 8 * nbg;
                    desc[nd++] = Desc{(u32)(q - pk), (u32)(qe - q), n, (u32)(dst - T)};
                } else if (j == 3) {
                    if (len < 1) { ok = 0; break; }
                    pm = q[0];
                    if (pm == 0) desc[nd++] = Desc{(u32)(q + 1 - pk), len - 1, n, (u32)(dst - T)};
                    else if (pm > 4 || n > 65535) ok = 0;
                    else {
                        u32 nc = pm == 1 ? 4 : pm == 2 ? 6 : pm == 3 ? 3 : 2, acc = 0, h = 1 + 6 * (nc - 1), sa = h;
                        if (len < h) { ok = 0; break; }
                        for (u32 c = 0; c < nc; ++c) {
                            u32 cn = c + 1 < nc ? ld16(q + 1 + 2 * c) : n - acc;
                            u32 cl = c + 1 < nc ? ld32(q + 1 + 2 * (nc - 1) + 4 * c) : len - sa;
                            if (cn > n - acc || cl > len - sa) { ok = 0; break; }
                            pcnt[c] = cn; poff[c] = acc;
                            desc[nd++] = Desc{(u32)(q + sa - pk), cl, cn, (u32)(S - T) + acc};
                            acc += cn; sa += cl;
                        }
                        if (ok && sa != len) ok = 0;
                    }
                } else desc[nd++] = Desc{(u32)(q - pk), len, n, (u32)(dst - T)};
                a += len;
            }
            if (ok && a != length) ok = 0;
        } else if (ok && kind == 0) ok = length == 4 + 16 * n;
        else ok = 0;
    }
    __syncthreads();
    if (!ok) { if (tid == 0) status[b] = 1; return; }
    if (kind == 0) {
        for (u32 i = tid; i < n; i += blockDim.x) {
            o[2 * i] = ld64(pk + 4 + 16 * i);
            o[2 * i + 1] = ld64(pk + 12 + 16 * i);
        }
        return;
    }
    int g = tid >> 4, gl = tid & 15;
    u32 gmask = 0xffffu << (tid & 16);
    for (u32 d = g; d < nd; d += GROUPS) {
        Desc e = desc[d];
        if (!plane(pk + e.at, e.len, T + e.out, e.n, gl, gmask, tables + g * SLOTS, syms + g * (KEEP + 1), cums + g * (KEEP + 2)))
            if (gl == 0) atomicExch(&ok, 0);
    }
    __syncthreads();
    if (!ok) { if (tid == 0) status[b] = 2; return; }
    if (joint) {
        u32 bits = 2 + joint, coarse = 11 - bits, lm = (1u << bits) - 1, tm = (1u << coarse) - 1;
        for (u32 i = tid; i < n; i += blockDim.x) {
            u32 tile = X[i], local = Y[i];
            X[i] = (u16)(((tile & tm) << bits) | (local & lm));
            Y[i] = (u16)(((tile >> coarse) << bits) | (local >> bits));
        }
        __syncthreads();
    }
    if (warp == 0) {
        if (!joint) {
            if (ym == 1) xor_scan(Y, n, lane);
            else if (ym == 2) seg_add(Y, Y, n, lane, 0, T, Y, true);
            else if (ym == 3) seg_add(Y, Y, n, lane, 1, T, Y, true);
        }
    } else if (warp == 1) {
        u64 carry = t0;
        u32 used = 0;
        const u8 *big = pk + bigat;
        for (u32 i0 = 0; i0 < n; i0 += 32) {
            u32 i = i0 + lane;
            bool act = i < n;
            u32 dv = act && i ? T[i] : 0;
            bool esc = act && i && dv == 65535u;
            u32 m = __ballot_sync(0xffffffffu, esc);
            u64 step = esc ? ld64(big + 8 * (used + __popc(m & ((1u << lane) - 1)))) : (u64)dv;
            used += __popc(m);
            u64 s = wscan(step, [](u64 x, u64 y) { return x + y; }, lane) + carry;
            if (act) o[2 * i + 1] = s;
            carry = __shfl_sync(0xffffffffu, s, 31);
        }
        if (lane == 0 && used != nbig) atomicExch(&ok, 0);
    }
    __syncthreads();
    bool xfirst = pm == 2 || pm == 3;
    for (int pass = 0; pass < 2; ++pass) {
        bool doX = (pass == 0) == xfirst;
        if (doX) {
            if (!joint) {
                if (xm == 1 && warp == 0) seg_add(X, X, n, lane, 3, T, Y, true);
                else if (xm == 2 && warp == 0) seg_add(X, X, n, lane, 2, T, Y, true);
                else if (xm == 3) {
                    for (u32 k = tid; k < 4096; k += blockDim.x) last[k] = 0;
                    __syncthreads();
                    if (tid == 0)
                        for (u32 i = 0; i < n; ++i) { u32 key = (Y[i] & 2047) * 2 + (P[i] & 1); X[i] = last[key] = (u16)(last[key] + unzz(X[i])); }
                }
            }
        } else if (pm != 0) {
            if (pm <= 2) {
                if (tid == 0) {
                    u32 used[6] = {0, 0, 0, 0, 0, 0}, prev = 0;
                    for (u32 i = 0; i < n; ++i) {
                        u32 c = 0;
                        if (i) {
                            u32 same = T[i] == 0 && Y[i] == Y[i - 1], gt = X[i] > X[i - 1];
                            c = !same ? prev : pm == 1 ? 2 + prev : 2 + 2 * prev + gt;
                        }
                        if (used[c] >= pcnt[c]) { ok = 0; break; }
                        prev = P[i] = S[poff[c] + used[c]++];
                    }
                }
            } else if (warp == 0) {
                u32 used[3] = {0, 0, 0}, carry = 0;
                for (u32 i0 = 0; i0 < n; i0 += 32) {
                    u32 i = i0 + lane;
                    bool act = i < n;
                    u32 c = 0;
                    if (act && i) {
                        u32 same = T[i] == 0 && Y[i] == Y[i - 1];
                        c = pm == 3 ? (same ? 1 + (X[i] > X[i - 1]) : 0) : same;
                    }
                    u32 f = 0;
                    for (u32 k = 0; k < (pm == 3 ? 3u : 2u); ++k) {
                        u32 m = __ballot_sync(0xffffffffu, act && c == k);
                        if (act && c == k) f = S[poff[k] + used[k] + __popc(m & ((1u << lane) - 1))];
                        used[k] += __popc(m);
                    }
                    f = wscan(f & 1, [](u32 x, u32 y) { return x ^ y; }, lane) ^ carry;
                    if (act) P[i] = (u16)f;
                    carry = __shfl_sync(0xffffffffu, f, 31);
                }
                if (lane == 0) for (u32 k = 0; k < (pm == 3 ? 3u : 2u); ++k) if (used[k] != pcnt[k]) atomicExch(&ok, 0);
            }
        }
        __syncthreads();
    }
    if (!ok) { if (tid == 0) status[b] = 3; return; }
    for (u32 i = tid; i < n; i += blockDim.x)
        o[2 * i] = (u64)X[i] | ((u64)Y[i] << 16) | ((u64)(P[i] & 0xffff) << 32);
}
