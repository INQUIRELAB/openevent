typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define IMAX 9223372036854775807LL
#define IMIN (-IMAX - 1LL)
#define S_TPB 128
#define S_WPT 8
#define S_WPB (S_TPB * S_WPT)
#define S_SCAN 1024
#define OVF_CAP 524288u
#define CARRY_CAP 524288u

struct Evt3State {
    int first_th;
    int last_th;
    int wraps;
    int tl_any;
    int tl_after_th;
    int first_tl;
    u32 y_vbc;
    u32 g01;
    u32 ev0;
    u32 ev1;
    u32 flags;
    u32 pad;
};

struct ChunkStatus {
    i64 t_end;
    i64 events;
    i64 tail_events;
    i64 w_ready;
    int b_keep;
    u32 flags;
};

struct WinRange {
    i64 lo;
    i64 hi;
    u64 rcp;
    int b0;
    int b1;
};

__device__ __forceinline__ Evt3State e3_id() {
    Evt3State s;
    s.first_th = -1;
    s.last_th = -1;
    s.wraps = 0;
    s.tl_any = -1;
    s.tl_after_th = -1;
    s.first_tl = -1;
    s.y_vbc = 0u;
    s.g01 = 0u;
    s.ev0 = 0u;
    s.ev1 = 0u;
    s.flags = 0u;
    s.pad = 0u;
    return s;
}

__device__ __forceinline__ Evt3State e3_compose(const Evt3State &a, const Evt3State &b) {
    Evt3State r;
    u32 a_hy = a.flags & 1u;
    u32 b_hy = b.flags & 1u;
    u32 a_row = (a.y_vbc >> 12) & 1u;
    u32 b_hvb = b.flags & 2u;
    u32 y_part = b_hy ? (b.y_vbc & 0x1FFFu) : (a.y_vbc & 0x1FFFu);
    u32 vb_part = b_hvb ? (b.y_vbc & 0xFFFF0000u) : (a.y_vbc & 0xFFFF0000u);
    r.y_vbc = y_part | vb_part;
    u32 ag0 = a.g01 & 0xFFFFu;
    u32 ag1 = a.g01 >> 16;
    u32 bg0 = b.g01 & 0xFFFFu;
    u32 bg1 = b.g01 >> 16;
    u32 ar0 = a_hy ? a_row : 0u;
    u32 ar1 = a_hy ? a_row : 1u;
    u32 rg0 = b_hvb ? (ar0 ? bg1 : bg0) : min(1024u, ag0 + (ar0 ? bg1 : bg0));
    u32 rg1 = b_hvb ? (ar1 ? bg1 : bg0) : min(1024u, ag1 + (ar1 ? bg1 : bg0));
    r.g01 = rg0 | (rg1 << 16);
    r.ev0 = a.ev0 + (ar0 ? b.ev1 : b.ev0);
    r.ev1 = a.ev1 + (ar1 ? b.ev1 : b.ev0);
    u32 a_g0 = (a.flags >> 6) & 1u;
    u32 a_g1 = (a.flags >> 8) & 1u;
    u32 b_g0 = (b.flags >> 6) & 1u;
    u32 b_g1 = (b.flags >> 8) & 1u;
    u32 r_g0 = a_g0 | (ar0 ? b_g1 : b_g0);
    u32 r_g1 = a_g1 | (ar1 ? b_g1 : b_g0);
    u32 fl = (a.flags & (1u | 2u | 8u | 16u | 32u)) | (b.flags & (1u | 2u | 8u | 16u | 32u)) | (r_g0 << 6) | (r_g1 << 8);
    r.tl_any = (b.tl_any >= 0) ? b.tl_any : a.tl_any;
    if (b.first_th < 0) {
        r.first_th = a.first_th;
        r.last_th = a.last_th;
        r.wraps = a.wraps;
        r.tl_after_th = (b.tl_any >= 0) ? b.tl_any : a.tl_after_th;
        int a_eff = (a.first_th >= 0) ? a.tl_after_th : a.tl_any;
        if (a_eff >= 0 && b.first_tl >= 0 && b.first_tl < a_eff) fl |= 32u;
        r.first_tl = (a.first_tl >= 0) ? a.first_tl : ((a.flags & 4u) ? -1 : b.first_tl);
        fl |= (a.flags & (4u | 128u));
    } else if (a.first_th < 0) {
        r.first_th = b.first_th;
        r.last_th = b.last_th;
        r.wraps = b.wraps;
        r.tl_after_th = b.tl_after_th;
        if (a.tl_any >= 0 && b.first_tl >= 0 && b.first_tl < a.tl_any) fl |= 128u;
        r.first_tl = (a.first_tl >= 0) ? a.first_tl : b.first_tl;
        fl |= (b.flags & (4u | 128u));
    } else {
        int jw = (a.last_th >= b.first_th + 2048) ? 1 : 0;
        if (b.first_th < a.last_th && !jw) fl |= 8u;
        int jchg = (a.last_th != b.first_th) ? 1 : 0;
        r.first_th = a.first_th;
        r.last_th = b.last_th;
        r.wraps = a.wraps + b.wraps + jw;
        fl |= ((a.flags | b.flags) & 4u) | (jchg ? 4u : 0u) | (a.flags & 128u);
        if ((b.flags & 4u) || jchg) {
            r.tl_after_th = b.tl_after_th;
        } else {
            if (b.flags & 128u) fl |= 32u;
            if (a.tl_after_th >= 0 && b.first_tl >= 0 && b.first_tl < a.tl_after_th) fl |= 32u;
            r.tl_after_th = (b.tl_any >= 0) ? b.tl_any : a.tl_after_th;
        }
        r.first_tl = (a.first_tl >= 0) ? a.first_tl : ((a.flags & 4u) ? -1 : (jchg ? -1 : b.first_tl));
    }
    r.flags = fl;
    r.pad = 0u;
    return r;
}

__device__ __forceinline__ void e3_step(Evt3State &s, u16 wd, u16 w1, u16 w2, int rem, int H, int Wf, int Hf) {
    u32 ty = (u32)wd >> 12;
    u32 c = (u32)wd & 0xFFFu;
    if (ty <= 1u) {
        u32 row = (ty == 0u && (int)c < H) ? 1u : 0u;
        s.y_vbc = (s.y_vbc & 0xFFFF0000u) | c | (row << 12);
        s.flags |= 1u;
    } else if (ty == 2u) {
        s.flags |= 16u;
        if (s.flags & 1u) {
            if ((s.y_vbc >> 12) & 1u) {
                ++s.ev0;
                ++s.ev1;
                if ((int)(c & 0x7FFu) >= Wf || (int)(s.y_vbc & 0xFFFu) >= Hf) s.flags |= (64u | 256u);
            }
        } else {
            ++s.ev1;
            if ((int)(c & 0x7FFu) >= Wf) s.flags |= 256u;
        }
    } else if (ty == 3u) {
        s.y_vbc = (s.y_vbc & 0x0000FFFFu) | (c << 16);
        s.g01 = 0u;
        s.flags |= 2u;
    } else if (ty == 4u) {
        if (rem >= 3 && ((u32)w1 >> 12) == 4u && ((u32)w2 >> 12) == 5u) {
            u32 m = c | (((u32)w1 & 0xFFFu) << 12) | (((u32)w2 & 0xFFu) << 24);
            u32 cnt = (u32)__popc(m);
            s.flags |= 16u;
            if (s.flags & 1u) {
                if ((s.y_vbc >> 12) & 1u) {
                    u32 g0 = min(1024u, (s.g01 & 0xFFFFu) + 1u);
                    u32 g1 = min(1024u, (s.g01 >> 16) + 1u);
                    s.g01 = g0 | (g1 << 16);
                    s.ev0 += cnt;
                    s.ev1 += cnt;
                    if ((int)(s.y_vbc & 0xFFFu) >= Hf && cnt) s.flags |= (64u | 256u);
                }
            } else {
                u32 g0 = s.g01 & 0xFFFFu;
                u32 g1 = min(1024u, (s.g01 >> 16) + 1u);
                s.g01 = g0 | (g1 << 16);
                s.ev1 += cnt;
            }
        }
    } else if (ty == 6u) {
        int ci = (int)c;
        if (s.first_th < 0) {
            if (s.tl_any >= 0 && ci < s.tl_any) s.flags |= 32u;
            if (s.first_tl < 0) s.first_tl = ci;
            s.tl_any = ci;
        } else {
            if (s.tl_after_th >= 0 && ci < s.tl_after_th) s.flags |= 32u;
            if (!(s.flags & 4u)) {
                if (s.first_tl < 0) s.first_tl = ci;
                else if (s.tl_any >= 0 && ci < s.tl_any) s.flags |= 128u;
            }
            s.tl_any = ci;
            s.tl_after_th = ci;
        }
    } else if (ty == 8u) {
        int hv = (int)c;
        if (s.first_th < 0) {
            s.first_th = hv;
            s.last_th = hv;
            s.tl_after_th = -1;
        } else {
            int wr = (s.last_th >= hv + 2048) ? 1 : 0;
            if (hv < s.last_th && !wr) s.flags |= 8u;
            s.wraps += wr;
            if (hv != s.last_th) {
                s.flags |= 4u;
                s.tl_after_th = -1;
            }
            s.last_th = hv;
        }
    }
}

__device__ __forceinline__ Evt3State shfl_up_e3(const Evt3State &s, int o) {
    Evt3State r;
    r.first_th = __shfl_up_sync(0xFFFFFFFFu, s.first_th, o);
    r.last_th = __shfl_up_sync(0xFFFFFFFFu, s.last_th, o);
    r.wraps = __shfl_up_sync(0xFFFFFFFFu, s.wraps, o);
    r.tl_any = __shfl_up_sync(0xFFFFFFFFu, s.tl_any, o);
    r.tl_after_th = __shfl_up_sync(0xFFFFFFFFu, s.tl_after_th, o);
    r.first_tl = __shfl_up_sync(0xFFFFFFFFu, s.first_tl, o);
    r.y_vbc = __shfl_up_sync(0xFFFFFFFFu, s.y_vbc, o);
    r.g01 = __shfl_up_sync(0xFFFFFFFFu, s.g01, o);
    r.ev0 = __shfl_up_sync(0xFFFFFFFFu, s.ev0, o);
    r.ev1 = __shfl_up_sync(0xFFFFFFFFu, s.ev1, o);
    r.flags = __shfl_up_sync(0xFFFFFFFFu, s.flags, o);
    r.pad = 0u;
    return r;
}

__device__ __forceinline__ Evt3State warp_incl_e3(Evt3State v) {
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        Evt3State u = shfl_up_e3(v, o);
        if (lane >= o) v = e3_compose(u, v);
    }
    return v;
}

template <int NW>
__device__ __forceinline__ Evt3State block_excl_e3(const Evt3State &v, Evt3State *sw) {
    int lane = threadIdx.x & 31;
    int w = threadIdx.x >> 5;
    Evt3State inc = warp_incl_e3(v);
    Evt3State ex = shfl_up_e3(inc, 1);
    if (lane == 0) ex = e3_id();
    if (lane == 31) sw[w] = inc;
    __syncthreads();
    if (w == 0) {
        Evt3State a = (lane < NW) ? sw[lane] : e3_id();
        Evt3State ai = warp_incl_e3(a);
        Evt3State ae = shfl_up_e3(ai, 1);
        if (lane == 0) ae = e3_id();
        if (lane < NW) sw[32 + lane] = ae;
        if (lane == NW - 1) sw[64] = ai;
    }
    __syncthreads();
    return e3_compose(sw[32 + w], ex);
}

__device__ __forceinline__ int load8(const u16 *__restrict__ words, i64 nw, i64 i0, u16 (&w)[10]) {
    i64 rem = nw - i0;
    int nv = rem >= 8 ? 8 : (rem > 0 ? (int)rem : 0);
    if (nv == 8 && ((((u64)(words + i0)) & 15ull) == 0ull)) {
        uint4 u = __ldg(reinterpret_cast<const uint4 *>(words + i0));
        w[0] = (u16)(u.x & 0xFFFFu);
        w[1] = (u16)(u.x >> 16);
        w[2] = (u16)(u.y & 0xFFFFu);
        w[3] = (u16)(u.y >> 16);
        w[4] = (u16)(u.z & 0xFFFFu);
        w[5] = (u16)(u.z >> 16);
        w[6] = (u16)(u.w & 0xFFFFu);
        w[7] = (u16)(u.w >> 16);
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = (k < nv) ? __ldg(words + i0 + k) : (u16)0;
    }
    w[8] = (i0 + 8 < nw) ? __ldg(words + i0 + 8) : (u16)0;
    w[9] = (i0 + 9 < nw) ? __ldg(words + i0 + 9) : (u16)0;
    return nv;
}

__device__ __forceinline__ i64 state_t(const Evt3State &st, i64 shift) {
    i64 low = (st.tl_after_th >= 0) ? (i64)st.tl_after_th : 0LL;
    return (((i64)st.wraps << 24) | ((i64)st.last_th << 12) | low) - shift;
}

__device__ __forceinline__ i64 win_start(const i64 *ends, i64 gw, i64 L, int closed) {
    return ends ? (ends[gw] - L) : (gw * L - (i64)closed);
}

__device__ __forceinline__ i64 win_end(const i64 *ends, i64 gw, i64 L) {
    return ends ? ends[gw] : ((gw + 1) * L - 1);
}

extern "C" __global__ void __launch_bounds__(S_TPB) k_s_summ(
    const u16 *__restrict__ words, i64 nw, int H, int Wf, int Hf, Evt3State *__restrict__ summ
) {
    __shared__ Evt3State sw[65];
    i64 b0 = (i64)blockIdx.x * S_WPB;
    if (b0 >= nw) return;
    u16 w[10];
    i64 i0 = b0 + (i64)threadIdx.x * S_WPT;
    int nv = load8(words, nw, i0, w);
    Evt3State s = e3_id();
#pragma unroll
    for (int k = 0; k < S_WPT; ++k) {
        if (k < nv) e3_step(s, w[k], w[k + 1], w[k + 2], (int)min(3LL, nw - (i0 + k)), H, Wf, Hf);
    }
    block_excl_e3<S_TPB / 32>(s, sw);
    if (threadIdx.x == 0) summ[blockIdx.x] = sw[64];
}

extern "C" __global__ void __launch_bounds__(S_SCAN) k_s_scan(
    const Evt3State *__restrict__ summ, Evt3State *__restrict__ bpre,
    i64 *__restrict__ blk_ts, i64 *__restrict__ blk_te,
    int nb, const Evt3State *__restrict__ carry_in, Evt3State *__restrict__ carry_out,
    i64 shift, const i64 *__restrict__ ends, i64 n_ends, i64 w_next, i64 L, int closed,
    int is_eof, i64 prev_tail_ev, ChunkStatus *__restrict__ status
) {
    __shared__ Evt3State sw[65];
    int tid = threadIdx.x;
    int per = (nb + S_SCAN - 1) / S_SCAN;
    int b = tid * per;
    int e = min(nb, b + per);
    Evt3State agg = e3_id();
    for (int c = b; c < e; ++c) agg = e3_compose(agg, summ[c]);
    Evt3State ex = block_excl_e3<S_SCAN / 32>(agg, sw);
    Evt3State cin = *carry_in;
    Evt3State run = e3_compose(cin, ex);
    for (int c = b; c < e; ++c) {
        bpre[c] = run;
        blk_ts[c] = state_t(run, shift);
        run = e3_compose(run, summ[c]);
        blk_te[c] = state_t(run, shift);
    }
    __syncthreads();
    if (tid == 0) {
        Evt3State fin = e3_compose(cin, sw[64]);
        bpre[nb] = fin;
        i64 t_end = state_t(fin, shift);
        i64 total_ev = (i64)fin.ev0;
        i64 new_ev = total_ev - prev_tail_ev;
        i64 wr = w_next;
        if (is_eof) {
            if (ends) {
                wr = n_ends;
            } else {
                wr = (total_ev > 0 || w_next > 0) ? (t_end >= 0 ? (t_end / L + 1) : 0) : 0;
                if (wr < w_next) wr = w_next;
            }
        } else {
            if (ends) {
                i64 a = w_next, z = n_ends;
                while (a < z) {
                    i64 m = (a + z) >> 1;
                    if (ends[m] < t_end) a = m + 1; else z = m;
                }
                wr = a;
            } else {
                wr = t_end > 0 ? (t_end / L) : 0;
                if (wr < w_next) wr = w_next;
            }
        }
        int bk = nb;
        i64 tail_ev = 0;
        if (!is_eof) {
            bool more = ends ? (wr < n_ends) : true;
            if (more) {
                i64 need_t = win_start(ends, wr, L, closed);
                int a = 0, z = nb;
                while (a < z) {
                    int m = (a + z) >> 1;
                    if (blk_te[m] >= need_t) z = m; else a = m + 1;
                }
                bk = a;
                if (bk > 0) --bk;
                tail_ev = total_ev - (i64)bpre[bk].ev0;
            }
        }
        Evt3State cout = bpre[bk];
        cout.first_th = cout.last_th;
        cout.first_tl = -1;
        cout.ev0 = 0u;
        cout.ev1 = 0u;
        cout.flags = (cout.flags & (1u | 2u)) | 4u;
        cout.pad = 0u;
        *carry_out = cout;
        status->t_end = t_end;
        status->events = new_ev;
        status->tail_events = tail_ev;
        status->w_ready = wr;
        status->b_keep = bk;
        status->flags = fin.flags;
    }
}

__device__ __forceinline__ void decode_init(const Evt3State &st, i64 shift, i64 &loops, i64 &base, i64 &low, int &prev, int &g, bool &row, u32 &yv, bool &hasvb, u32 &vbc) {
    loops = (i64)st.wraps;
    prev = st.last_th;
    low = (st.tl_after_th >= 0) ? (i64)st.tl_after_th : 0LL;
    base = ((loops << 24) | ((i64)prev << 12)) - shift;
    yv = st.y_vbc & 0xFFFu;
    row = ((st.flags & 1u) != 0u) && (((st.y_vbc >> 12) & 1u) != 0u);
    hasvb = (st.flags & 2u) != 0u;
    vbc = (st.y_vbc >> 16) & 0xFFFu;
    g = (int)(st.g01 & 0xFFFFu);
}

__device__ __forceinline__ i64 block_reduce_min(i64 v, i64 *sh) {
    int lane = threadIdx.x & 31;
    int w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_down_sync(0xFFFFFFFFu, v, o));
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        i64 x = (lane < S_TPB / 32) ? sh[lane] : IMAX;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x = min(x, __shfl_down_sync(0xFFFFFFFFu, x, o));
        if (lane == 0) sh[0] = x;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ i64 block_reduce_max(i64 v, i64 *sh) {
    int lane = threadIdx.x & 31;
    int w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_down_sync(0xFFFFFFFFu, v, o));
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        i64 x = (lane < S_TPB / 32) ? sh[lane] : IMIN;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x = max(x, __shfl_down_sync(0xFFFFFFFFu, x, o));
        if (lane == 0) sh[0] = x;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ void eval_block_minmax(
    const u16 *__restrict__ words, i64 nw, int b, const Evt3State &pre, i64 shift,
    int H, int W, i64 start_w, i64 end_w, i64 &tmin, i64 &tmax, Evt3State *sw
) {
    i64 i0 = (i64)b * S_WPB + (i64)threadIdx.x * S_WPT;
    u16 w[10];
    int nv = load8(words, nw, i0, w);
    Evt3State s = e3_id();
#pragma unroll
    for (int k = 0; k < S_WPT; ++k) {
        if (k < nv) e3_step(s, w[k], w[k + 1], w[k + 2], (int)min(3LL, nw - (i0 + k)), H, W, H);
    }
    Evt3State ex = block_excl_e3<S_TPB / 32>(s, sw);
    Evt3State st = e3_compose(pre, ex);
    i64 loops, base, low;
    int prev, g;
    bool row, hasvb;
    u32 yv, vbc;
    decode_init(st, shift, loops, base, low, prev, g, row, yv, hasvb, vbc);
    tmin = IMAX;
    tmax = IMIN;
#pragma unroll 1
    for (int k = 0; k < S_WPT; ++k) {
        if (k >= nv) break;
        u16 wd = w[k];
        u32 ty = (u32)wd >> 12;
        u32 c = (u32)wd & 0xFFFu;
        if (ty <= 1u) {
            row = (ty == 0u && (int)c < H);
            yv = c;
        } else if (ty == 2u) {
            if (row) {
                i64 t = base + low;
                if (t >= start_w && t <= end_w) { tmin = min(tmin, t); tmax = max(tmax, t); }
            }
        } else if (ty == 3u) {
            hasvb = true;
            vbc = c;
            g = 0;
        } else if (ty == 4u) {
            if (i0 + k + 2 < nw && ((u32)w[k + 1] >> 12) == 4u && ((u32)w[k + 2] >> 12) == 5u && row) {
                int bx = (int)(vbc & 0x7FFu) + 32 * g;
                ++g;
                if (hasvb && bx + 32 <= W) {
                    u32 m = c | (((u32)w[k + 1] & 0xFFFu) << 12) | (((u32)w[k + 2] & 0xFFu) << 24);
                    if (m) {
                        i64 t = base + low;
                        if (t >= start_w && t <= end_w) { tmin = min(tmin, t); tmax = max(tmax, t); }
                    }
                }
            }
        } else if (ty == 6u) {
            low = (i64)c;
        } else if (ty == 8u) {
            int hv = (int)c;
            if (prev >= hv + 2048) ++loops;
            if (hv != prev) low = 0;
            prev = hv;
            base = ((loops << 24) | ((i64)hv << 12)) - shift;
        }
    }
}

extern "C" __global__ void __launch_bounds__(S_TPB) k_s_bounds(
    const u16 *__restrict__ words, i64 nw, const Evt3State *__restrict__ summ,
    const Evt3State *__restrict__ bpre, const i64 *__restrict__ blk_ts, const i64 *__restrict__ blk_te,
    int nb, i64 shift, const i64 *__restrict__ ends, i64 w_first, int n_win, i64 L, int closed,
    int H, int W, WinRange *__restrict__ wr
) {
    __shared__ Evt3State sw[65];
    __shared__ i64 red[S_TPB / 32];
    int wi = (int)blockIdx.x;
    if (wi >= n_win) return;
    i64 gw = w_first + wi;
    i64 start_w = win_start(ends, gw, L, closed);
    i64 end_w = win_end(ends, gw, L);
    int a = 0, z = nb;
    while (a < z) {
        int m = (a + z) >> 1;
        if (blk_te[m] >= start_w) z = m; else a = m + 1;
    }
    int b0 = a;
    a = 0; z = nb;
    while (a < z) {
        int m = (a + z) >> 1;
        if (blk_ts[m] > end_w) z = m; else a = m + 1;
    }
    int b1 = a - 1;
    if (b0 >= nb || b1 < b0) {
        if (threadIdx.x == 0) {
            wr[wi].lo = 0;
            wr[wi].hi = -1;
            wr[wi].rcp = 0ull;
            wr[wi].b0 = 1;
            wr[wi].b1 = 0;
        }
        return;
    }
    i64 lo = IMAX;
    int bf = 1;
    for (int b = b0; b <= b1; ++b) {
        if ((summ[b].flags & 16u) == 0u) continue;
        i64 tmin, tmax;
        eval_block_minmax(words, nw, b, bpre[b], shift, H, W, start_w, end_w, tmin, tmax, sw);
        i64 mn = block_reduce_min(tmin, red);
        if (mn != IMAX) {
            lo = mn;
            bf = b;
            break;
        }
    }
    if (lo == IMAX) {
        if (threadIdx.x == 0) {
            wr[wi].lo = 0;
            wr[wi].hi = -1;
            wr[wi].rcp = 0ull;
            wr[wi].b0 = 1;
            wr[wi].b1 = 0;
        }
        return;
    }
    i64 hi = IMIN;
    int bl = bf;
    for (int b = b1; b >= bf; --b) {
        if ((summ[b].flags & 16u) == 0u) continue;
        i64 tmin, tmax;
        eval_block_minmax(words, nw, b, bpre[b], shift, H, W, start_w, end_w, tmin, tmax, sw);
        i64 mx = block_reduce_max(tmax, red);
        if (mx != IMIN) {
            hi = mx;
            bl = b;
            break;
        }
    }
    if (threadIdx.x == 0) {
        i64 span = max(hi - lo, 1LL);
        u64 rcp = (span >= 2LL) ? ((~0ull) / (u64)span + 1ull) : 0ull;
        wr[wi].lo = lo;
        wr[wi].hi = hi;
        wr[wi].rcp = rcp;
        wr[wi].b0 = bf;
        wr[wi].b1 = bl;
    }
}

__device__ __forceinline__ int fast_bin(i64 t, i64 lo, i64 span, u64 rcp, int bins) {
    if (span <= 1LL || t <= lo) return 0;
    u64 num = (u64)(t - lo) * (u64)bins;
    u64 b = (rcp != 0ull) ? __umul64hi(num, rcp) : (num / (u64)span);
    return b < (u64)bins ? (int)b : (bins - 1);
}

__device__ __forceinline__ u32 add_u8x4(u32 a, u32 b) {
    u32 lo = (a & 0x00FF00FFu) + (b & 0x00FF00FFu);
    u32 hi = ((a >> 8) & 0x00FF00FFu) + ((b >> 8) & 0x00FF00FFu);
    return (lo & 0x00FF00FFu) | ((hi & 0x00FF00FFu) << 8);
}

__device__ __forceinline__ u32 add_u8x4_sat(u32 a, u32 b, u32 cutoff) {
    u32 r = 0u;
#pragma unroll
    for (int s = 0; s < 32; s += 8) {
        u32 v = ((a >> s) & 0xFFu) + ((b >> s) & 0xFFu);
        if (v > cutoff) v = cutoff;
        r |= (v << s);
    }
    return r;
}

__device__ __forceinline__ u32 byte_gt_mask(u32 v, u32 cutoff) {
    u32 add = (127u - cutoff) * 0x01010101u;
    u32 lo = ((v & 0x7F7F7F7Fu) + add) & 0x80808080u;
    return (v & 0x80808080u) | lo;
}

struct SpatialState {
    u32 y_vbc;
    u32 g01;
    u32 flags;
};

__device__ __forceinline__ SpatialState sp_id() {
    SpatialState s = {0u, 0u, 0u};
    return s;
}

__device__ __forceinline__ SpatialState sp_from_e3(const Evt3State &e) {
    SpatialState s = {e.y_vbc, e.g01, e.flags & 3u};
    return s;
}

__device__ __forceinline__ SpatialState sp_compose(const SpatialState &a, const SpatialState &b) {
    SpatialState r;
    u32 a_hy = a.flags & 1u;
    u32 b_hy = b.flags & 1u;
    u32 a_row = (a.y_vbc >> 12) & 1u;
    u32 b_hvb = b.flags & 2u;
    u32 y_part = b_hy ? (b.y_vbc & 0x1FFFu) : (a.y_vbc & 0x1FFFu);
    u32 vb_part = b_hvb ? (b.y_vbc & 0xFFFF0000u) : (a.y_vbc & 0xFFFF0000u);
    r.y_vbc = y_part | vb_part;
    u32 ag0 = a.g01 & 0xFFFFu;
    u32 ag1 = a.g01 >> 16;
    u32 bg0 = b.g01 & 0xFFFFu;
    u32 bg1 = b.g01 >> 16;
    u32 ar0 = a_hy ? a_row : 0u;
    u32 ar1 = a_hy ? a_row : 1u;
    u32 rg0 = b_hvb ? (ar0 ? bg1 : bg0) : min(1024u, ag0 + (ar0 ? bg1 : bg0));
    u32 rg1 = b_hvb ? (ar1 ? bg1 : bg0) : min(1024u, ag1 + (ar1 ? bg1 : bg0));
    r.g01 = rg0 | (rg1 << 16);
    r.flags = (a.flags | b.flags) & 3u;
    return r;
}

__device__ __forceinline__ void sp_step(SpatialState &s, u16 wd, u16 w1, u16 w2, int rem, int H) {
    u32 ty = (u32)wd >> 12;
    u32 c = (u32)wd & 0xFFFu;
    if (ty <= 1u) {
        u32 row = (ty == 0u && (int)c < H) ? 1u : 0u;
        s.y_vbc = (s.y_vbc & 0xFFFF0000u) | c | (row << 12);
        s.flags |= 1u;
    } else if (ty == 3u) {
        s.y_vbc = (s.y_vbc & 0x0000FFFFu) | (c << 16);
        s.g01 = 0u;
        s.flags |= 2u;
    } else if (ty == 4u) {
        if (rem >= 3 && ((u32)w1 >> 12) == 4u && ((u32)w2 >> 12) == 5u) {
            if (s.flags & 1u) {
                if ((s.y_vbc >> 12) & 1u) {
                    u32 g0 = min(1024u, (s.g01 & 0xFFFFu) + 1u);
                    u32 g1 = min(1024u, (s.g01 >> 16) + 1u);
                    s.g01 = g0 | (g1 << 16);
                }
            } else {
                u32 g0 = s.g01 & 0xFFFFu;
                u32 g1 = min(1024u, (s.g01 >> 16) + 1u);
                s.g01 = g0 | (g1 << 16);
            }
        }
    }
}

__device__ __forceinline__ SpatialState shfl_up_sp(const SpatialState &s, int o) {
    SpatialState r;
    r.y_vbc = __shfl_up_sync(0xFFFFFFFFu, s.y_vbc, o);
    r.g01 = __shfl_up_sync(0xFFFFFFFFu, s.g01, o);
    r.flags = __shfl_up_sync(0xFFFFFFFFu, s.flags, o);
    return r;
}

__device__ __forceinline__ SpatialState warp_incl_sp(SpatialState v) {
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        SpatialState u = shfl_up_sp(v, o);
        if (lane >= o) v = sp_compose(u, v);
    }
    return v;
}

template <int NW>
__device__ __forceinline__ SpatialState block_excl_sp(const SpatialState &v, SpatialState *sw) {
    int lane = threadIdx.x & 31;
    int w = threadIdx.x >> 5;
    SpatialState inc = warp_incl_sp(v);
    SpatialState ex = shfl_up_sp(inc, 1);
    if (lane == 0) ex = sp_id();
    if (lane == 31) sw[w] = inc;
    __syncthreads();
    if (w == 0) {
        SpatialState a = (lane < NW) ? sw[lane] : sp_id();
        SpatialState ai = warp_incl_sp(a);
        SpatialState ae = shfl_up_sp(ai, 1);
        if (lane == 0) ae = sp_id();
        if (lane < NW) sw[32 + lane] = ae;
    }
    __syncthreads();
    return sp_compose(sw[32 + w], ex);
}

template <bool FAST>
__device__ __forceinline__ void bump4_t(
    u32 *wp, u32 inc, u32 cutoff, int closed, u32 *out32, u32 *ovf_cnt, u32 *ovf_list, u32 *carry_cnt, u32 *carry_list
) {
    if (!inc) return;
    if (closed) {
        u32 old = atomicAdd(wp, inc);
        u32 nw = old + inc;
        if (cutoff <= 127u && (byte_gt_mask(nw, cutoff) & ~byte_gt_mask(old, cutoff))) {
            u32 pos = atomicAdd(ovf_cnt, 1u);
            if (pos < OVF_CAP) ovf_list[pos] = (u32)(wp - out32);
        }
        u32 c = (old ^ inc ^ nw) & 0x01010100u;
        if (c) {
            u32 cp = atomicAdd(carry_cnt, 1u);
            if (cp < CARRY_CAP) {
                u32 idx = (u32)(wp - out32);
                carry_list[cp] = idx | (((c >> 8) & 1u) << 29) | (((c >> 16) & 1u) << 30) | (((c >> 24) & 1u) << 31);
            } else {
                atomicMin(carry_cnt, CARRY_CAP);
                u32 cur = atomicAdd(wp, 0u);
                while (true) {
                    u32 corrected = __vsub4(cur, c);
                    u32 seen = atomicCAS(wp, cur, corrected);
                    if (seen == cur) break;
                    cur = seen;
                }
                atomicMax(ovf_cnt, OVF_CAP + 1u);
            }
        }
    } else {
        u32 init_v = add_u8x4_sat(0u, inc, cutoff);
        u32 old = atomicCAS(wp, 0u, init_v);
        if (old == 0u) return;
        while (true) {
            u32 nw = add_u8x4_sat(old, inc, cutoff);
            if (nw == old) return;
            u32 prev = atomicCAS(wp, old, nw);
            if (prev == old) return;
            old = prev;
        }
    }
}

template <bool FAST>
struct WordCacheT {
    u32 *wp;
    u32 inc;
    __device__ __forceinline__ void flush(u32 cutoff, int closed, u32 *out32, u32 *ovf_cnt, u32 *ovf_list, u32 *carry_cnt, u32 *carry_list) {
        if (inc) {
            bump4_t<FAST>(wp, inc, cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
            inc = 0u;
        }
    }
    __device__ __forceinline__ void add_byte(unsigned char *out, i64 cell, u32 cutoff, int closed, u32 *out32, u32 *ovf_cnt, u32 *ovf_list, u32 *carry_cnt, u32 *carry_list) {
        u32 *p = (u32 *)(out + (cell & ~3LL));
        u32 binc = 1u << ((u32)(cell & 3LL) * 8u);
        if (p == wp && ((inc >> ((u32)(cell & 3LL) * 8u)) & 0xFFu) < 250u) {
            inc += binc;
        } else {
            flush(cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
            wp = p;
            inc = binc;
        }
    }
};

template <bool FAST>
__device__ __forceinline__ void emit_vec_t(
    u32 m, int bx, int yv, int p, unsigned char *plane_base, int Wo, i64 P, int bins, int f, int nn, int hf,
    u32 cutoff, int closed, u32 *out32, u32 *ovf_cnt, u32 *ovf_list, u32 *carry_cnt, u32 *carry_list, WordCacheT<FAST> &wc
) {
    unsigned char *pb = plane_base + (i64)p * (i64)bins * P;
    if (f == 1) {
        unsigned char *row_ptr = pb + (i64)yv * Wo + bx;
        if ((((u64)row_ptr) & 3ull) == 0ull) {
            u32 *base_wp = (u32 *)row_ptr;
#pragma unroll 1
            for (int q = 0; q < 8; ++q) {
                u32 n4 = (m >> (q * 4)) & 0xFu;
                if (n4) {
                    u32 inc = (n4 & 1u) | ((n4 & 2u) << 7) | ((n4 & 4u) << 14) | ((n4 & 8u) << 21);
                    bump4_t<FAST>(base_wp + q, inc, cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
                }
            }
            return;
        }
        while (m) {
            int bit = __ffs(m) - 1;
            m &= m - 1;
            wc.add_byte(pb, (i64)yv * Wo + (bx + bit), cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
        }
        return;
    }
    if (nn && f == 2) {
        if ((yv & 1) == 0) return;
        int yy = yv >> 1;
        unsigned char *row_ptr = pb + (i64)yy * Wo + (bx >> 1);
        if ((bx & 7) == 0 && ((((u64)row_ptr) & 3ull) == 0ull)) {
            u32 odd = m & 0xAAAAAAAAu;
            if (!odd) return;
            u32 *base_wp = (u32 *)row_ptr;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                u32 g8 = (odd >> (q * 8)) & 0xAAu;
                if (g8) {
                    u32 inc = ((g8 >> 1) & 1u) | (((g8 >> 3) & 1u) << 8) | (((g8 >> 5) & 1u) << 16) | (((g8 >> 7) & 1u) << 24);
                    bump4_t<FAST>(base_wp + q, inc, cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
                }
            }
            return;
        }
        while (m) {
            int bit = __ffs(m) - 1;
            m &= m - 1;
            int xx = bx + bit;
            if (xx & 1) wc.add_byte(pb, (i64)yy * Wo + (xx >> 1), cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
        }
        return;
    }
    if (nn && (yv % f != hf)) return;
    int yy = yv / f;
    while (m) {
        int bit = __ffs(m) - 1;
        m &= m - 1;
        int xx = bx + bit;
        if (nn && (xx % f != hf)) continue;
        wc.add_byte(pb, (i64)yy * Wo + (xx / f), cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
    }
}

extern "C" __global__ void __launch_bounds__(S_TPB) k_s_last_t(
    const u16 *__restrict__ words, i64 nw, const Evt3State *__restrict__ summ,
    const Evt3State *__restrict__ bpre, int nb, i64 shift, int H, int W, i64 L, i64 w_next,
    ChunkStatus *__restrict__ status
) {
    __shared__ Evt3State sw[65];
    __shared__ i64 red[S_TPB / 32];
    i64 mx = IMIN;
    for (int b = nb - 1; b >= 0; --b) {
        if ((summ[b].flags & 16u) == 0u) continue;
        i64 tmin, tmax;
        eval_block_minmax(words, nw, b, bpre[b], shift, H, W, IMIN, IMAX, tmin, tmax, sw);
        mx = block_reduce_max(tmax, red);
        if (mx != IMIN) break;
    }
    if (threadIdx.x == 0) {
        i64 wr = (mx != IMIN && mx >= 0) ? (mx / L + 1) : 0;
        if (wr < w_next) wr = w_next;
        status->w_ready = wr;
    }
}

template <bool FAST>
__device__ __forceinline__ void decode_block_impl(
    const u16 *__restrict__ words, i64 nw, const Evt3State *__restrict__ summ,
    const Evt3State *__restrict__ bpre, const i64 *__restrict__ blk_ts, const i64 *__restrict__ blk_te,
    int b, i64 shift, const i64 *__restrict__ ends, i64 w_batch0, int n_batch,
    const WinRange *__restrict__ wr, i64 L, int closed, int H, int W, int Ho, int Wo, int f_signed,
    int bins, u32 cutoff, unsigned char *__restrict__ out, u32 *__restrict__ out32, u32 *__restrict__ ovf_cnt, u32 *__restrict__ ovf_list,
    u32 *__restrict__ carry_cnt, u32 *__restrict__ carry_list, Evt3State *sw, int &s_wa, int &s_wb, int &s_fast_bin
) {
    if ((summ[b].flags & 16u) == 0u) return;
    if (blk_te[b] < win_start(ends, w_batch0, L, closed) || blk_ts[b] > win_end(ends, w_batch0 + n_batch - 1, L)) return;
    if (threadIdx.x == 0) {
        i64 ts = blk_ts[b];
        i64 te = blk_te[b];
        int a = 0, z = n_batch;
        while (a < z) {
            int m = (a + z) >> 1;
            if (win_end(ends, w_batch0 + m, L) >= ts) z = m; else a = m + 1;
        }
        int wa = a;
        a = wa; z = n_batch;
        while (a < z) {
            int m = (a + z) >> 1;
            if (win_start(ends, w_batch0 + m, L, closed) > te) z = m; else a = m + 1;
        }
        int wb = a;
        int fb = -1;
        if (wb - wa == 1) {
            WinRange r = wr[wa];
            if (r.hi >= r.lo) {
                i64 sw0 = win_start(ends, w_batch0 + wa, L, closed);
                i64 ew0 = win_end(ends, w_batch0 + wa, L);
                if (ts >= sw0 && te <= ew0 && ts <= r.hi && te >= r.lo) {
                    i64 span = max(r.hi - r.lo, 1LL);
                    int b_lo = fast_bin(max(ts, r.lo), r.lo, span, r.rcp, bins);
                    int b_hi = fast_bin(min(te, r.hi), r.lo, span, r.rcp, bins);
                    if (b_lo == b_hi) fb = b_lo;
                }
            } else {
                wb = wa;
            }
        }
        s_wa = wa;
        s_wb = wb;
        s_fast_bin = fb;
    }
    __syncthreads();
    int wa = s_wa, wb = s_wb, fb = s_fast_bin;
    if (wa >= wb) return;
    i64 i0 = (i64)b * S_WPB + (i64)threadIdx.x * S_WPT;
    u16 w[10];
    int nv = load8(words, nw, i0, w);
    int f = abs(f_signed);
    int nn = f_signed < 0;
    int hf = f >> 1;
    i64 P = (i64)Ho * Wo;
    i64 C = 2LL * (i64)bins * P;
    WordCacheT<FAST> wc = {0, 0u};

    if (fb >= 0) {
        SpatialState s = sp_id();
#pragma unroll
        for (int k = 0; k < S_WPT; ++k) {
            if (k < nv) sp_step(s, w[k], w[k + 1], w[k + 2], (int)min(3LL, nw - (i0 + k)), H);
        }
        SpatialState ex = block_excl_sp<S_TPB / 32>(s, (SpatialState *)sw);
        SpatialState st = sp_compose(sp_from_e3(bpre[b]), ex);
        u32 yv = st.y_vbc & 0xFFFu;
        bool row = ((st.flags & 1u) != 0u) && (((st.y_vbc >> 12) & 1u) != 0u);
        bool hasvb = (st.flags & 2u) != 0u;
        u32 vbc = (st.y_vbc >> 16) & 0xFFFu;
        int g = (int)(st.g01 & 0xFFFFu);
        unsigned char *plane_base = out + (i64)wa * C + (i64)fb * P;
#pragma unroll
        for (int k = 0; k < S_WPT; ++k) {
            if (k >= nv) break;
            u16 wd = w[k];
            u32 ty = (u32)wd >> 12;
            u32 c = (u32)wd & 0xFFFu;
            if (ty <= 1u) {
                row = (ty == 0u && (int)c < H);
                yv = c;
            } else if (ty == 2u) {
                if (row) {
                    int x = (int)(c & 0x7FFu);
                    if (x < W) {
                        int y = (int)yv;
                        int p = (int)((c >> 11) & 1u);
                        if (f == 1) {
                            wc.add_byte(plane_base + (i64)p * (i64)bins * P, (i64)y * Wo + x, cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
                        } else if (nn && f == 2) {
                            if ((x & y) & 1) wc.add_byte(plane_base + (i64)p * (i64)bins * P, (i64)(y >> 1) * Wo + (x >> 1), cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
                        } else if (!nn || (x % f == hf && y % f == hf)) {
                            wc.add_byte(plane_base + (i64)p * (i64)bins * P, (i64)(y / f) * Wo + (x / f), cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
                        }
                    }
                }
            } else if (ty == 3u) {
                hasvb = true;
                vbc = c;
                g = 0;
            } else if (ty == 4u) {
                if (i0 + k + 2 < nw && ((u32)w[k + 1] >> 12) == 4u && ((u32)w[k + 2] >> 12) == 5u && row) {
                    int bx = (int)(vbc & 0x7FFu) + 32 * g;
                    ++g;
                    if (hasvb && bx + 32 <= W) {
                        u32 m = c | (((u32)w[k + 1] & 0xFFFu) << 12) | (((u32)w[k + 2] & 0xFFu) << 24);
                        if (m) emit_vec_t<FAST>(m, bx, (int)yv, (int)((vbc >> 11) & 1u), plane_base, Wo, P, bins, f, nn, hf, cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list, wc);
                    }
                }
            }
        }
        wc.flush(cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
        return;
    }

    Evt3State s = e3_id();
#pragma unroll 1
    for (int k = 0; k < S_WPT; ++k) {
        if (k < nv) e3_step(s, w[k], w[k + 1], w[k + 2], (int)min(3LL, nw - (i0 + k)), H, W, H);
    }
    Evt3State ex = block_excl_e3<S_TPB / 32>(s, sw);
    Evt3State st = e3_compose(bpre[b], ex);
    i64 loops, base, low;
    int prev, g;
    bool row, hasvb;
    u32 yv, vbc;
    decode_init(st, shift, loops, base, low, prev, g, row, yv, hasvb, vbc);
#pragma unroll 1
    for (int k = 0; k < S_WPT; ++k) {
        if (k >= nv) break;
        u16 wd = w[k];
        u32 ty = (u32)wd >> 12;
        u32 c = (u32)wd & 0xFFFu;
        if (ty <= 1u) {
            row = (ty == 0u && (int)c < H);
            yv = c;
        } else if (ty == 2u) {
            if (row) {
                int x = (int)(c & 0x7FFu);
                if (x < W) {
                    i64 t = base + low;
                    int y = (int)yv;
                    int p = (int)((c >> 11) & 1u);
                    if (!nn || (x % f == hf && y % f == hf)) {
                        i64 pix = (i64)p * (i64)bins * P + (i64)(y / f) * Wo + (x / f);
                        for (int wi = wa; wi < wb; ++wi) {
                            WinRange r = wr[wi];
                            if (r.hi < r.lo) continue;
                            i64 sw0 = win_start(ends, w_batch0 + wi, L, closed);
                            i64 ew0 = win_end(ends, w_batch0 + wi, L);
                            if (t < sw0 || t > ew0) continue;
                            int bb = fast_bin(t, r.lo, max(r.hi - r.lo, 1LL), r.rcp, bins);
                            wc.add_byte(out, (i64)wi * C + (i64)bb * P + pix, cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
                        }
                    }
                }
            }
        } else if (ty == 3u) {
            hasvb = true;
            vbc = c;
            g = 0;
        } else if (ty == 4u) {
            if (i0 + k + 2 < nw && ((u32)w[k + 1] >> 12) == 4u && ((u32)w[k + 2] >> 12) == 5u && row) {
                int bx = (int)(vbc & 0x7FFu) + 32 * g;
                ++g;
                if (hasvb && bx + 32 <= W) {
                    u32 m = c | (((u32)w[k + 1] & 0xFFFu) << 12) | (((u32)w[k + 2] & 0xFFu) << 24);
                    if (m) {
                        i64 t = base + low;
                        int p = (int)((vbc >> 11) & 1u);
                        for (int wi = wa; wi < wb; ++wi) {
                            WinRange r = wr[wi];
                            if (r.hi < r.lo) continue;
                            i64 sw0 = win_start(ends, w_batch0 + wi, L, closed);
                            i64 ew0 = win_end(ends, w_batch0 + wi, L);
                            if (t < sw0 || t > ew0) continue;
                            int bb = fast_bin(t, r.lo, max(r.hi - r.lo, 1LL), r.rcp, bins);
                            emit_vec_t<FAST>(m, bx, (int)yv, p, out + (i64)wi * C + (i64)bb * P, Wo, P, bins, f, nn, hf, cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list, wc);
                        }
                    }
                }
            }
        } else if (ty == 6u) {
            low = (i64)c;
        } else if (ty == 8u) {
            int hv = (int)c;
            if (prev >= hv + 2048) ++loops;
            if (hv != prev) low = 0;
            prev = hv;
            base = ((loops << 24) | ((i64)hv << 12)) - shift;
        }
    }
    wc.flush(cutoff, closed, out32, ovf_cnt, ovf_list, carry_cnt, carry_list);
}

extern "C" __global__ void __launch_bounds__(S_TPB) k_s_decode(
    const u16 *__restrict__ words, i64 nw, const Evt3State *__restrict__ summ,
    const Evt3State *__restrict__ bpre, const i64 *__restrict__ blk_ts, const i64 *__restrict__ blk_te,
    int b_base, int nb_launch, i64 shift, const i64 *__restrict__ ends, i64 w_batch0, int n_batch,
    const WinRange *__restrict__ wr, i64 L, int closed, int H, int W, int Ho, int Wo, int f_signed,
    int bins, u32 cutoff, unsigned char *__restrict__ out, u32 *__restrict__ ovf_cnt, u32 *__restrict__ ovf_list,
    u32 *__restrict__ carry_cnt, u32 *__restrict__ carry_list
) {
    __shared__ Evt3State sw[65];
    __shared__ int s_wa, s_wb, s_fast_bin, s_b0, s_b1;
    if (threadIdx.x == 0) {
        int mb0 = b_base + nb_launch;
        int mb1 = b_base - 1;
        for (int i = 0; i < n_batch; ++i) {
            if (wr[i].hi >= wr[i].lo) {
                if (wr[i].b0 < mb0) mb0 = wr[i].b0;
                if (wr[i].b1 > mb1) mb1 = wr[i].b1;
            }
        }
        s_b0 = max(b_base, mb0);
        s_b1 = min(b_base + nb_launch - 1, mb1);
    }
    __syncthreads();
    int b0 = s_b0, b1 = s_b1;
    for (int b = b0 + (int)blockIdx.x; b <= b1; b += (int)gridDim.x) {
        decode_block_impl<true>(
            words, nw, summ, bpre, blk_ts, blk_te, b, shift, ends, w_batch0, n_batch,
            wr, L, closed, H, W, Ho, Wo, f_signed, bins, cutoff, out, (u32 *)out, ovf_cnt, ovf_list, carry_cnt, carry_list,
            sw, s_wa, s_wb, s_fast_bin
        );
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(1) k_s_fix_carry(
    u32 *__restrict__ out32, u32 cutoff, const u32 *__restrict__ carry_cnt,
    const u32 *__restrict__ carry_list
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    u32 cc = *carry_cnt;
    if (cc == 0u) return;
    if (cc > CARRY_CAP) cc = CARRY_CAP;
    for (u32 i = 0u; i < cc; ++i) {
        u32 e = carry_list[i];
        u32 idx = e & 0x1FFFFFFFu;
        u32 v = out32[idx];
        u32 b0 = v & 0xFFu;
        u32 b1 = (((v >> 8) & 0xFFu) - ((e >> 29) & 1u)) & 0xFFu;
        u32 b2 = (((v >> 16) & 0xFFu) - ((e >> 30) & 1u)) & 0xFFu;
        u32 b3 = (((v >> 24) & 0xFFu) - ((e >> 31) & 1u)) & 0xFFu;
        out32[idx] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    u32 c4 = cutoff * 0x01010101u;
    for (u32 i = 0u; i < cc; ++i) {
        u32 idx = carry_list[i] & 0x1FFFFFFFu;
        out32[idx] = __vminu4(out32[idx], c4);
    }
}

extern "C" __global__ void k_s_clamp(
    unsigned char *__restrict__ out, i64 total_bytes, u32 cutoff,
    const u32 *__restrict__ ovf_cnt, const u32 *__restrict__ ovf_list
) {
    u32 cnt = *ovf_cnt;
    u32 c4 = cutoff * 0x01010101u;
    if (cnt == 0u && cutoff <= 127u) return;
    if (cnt <= OVF_CAP && cutoff <= 127u) {
        u32 *out32 = (u32 *)out;
        for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += gridDim.x * blockDim.x) {
            u32 idx = ovf_list[i];
            out32[idx] = __vminu4(out32[idx], c4);
        }
        return;
    }
    i64 n16 = total_bytes >> 4;
    uint4 *q = (uint4 *)out;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (i64)gridDim.x * blockDim.x) {
        uint4 v = q[i];
        v.x = __vminu4(v.x, c4);
        v.y = __vminu4(v.y, c4);
        v.z = __vminu4(v.z, c4);
        v.w = __vminu4(v.w, c4);
        q[i] = v;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (i64 z = n16 << 4; z < total_bytes; ++z) {
            if (out[z] > (unsigned char)cutoff) out[z] = (unsigned char)cutoff;
        }
    }
}

struct SegDesc {
    Evt3State carry_in;
    i64 raw_off_words;
    i64 nw;
    i64 shift;
    const i64 *ends;
    i64 w_first;
    int b_off;
    int nb;
    int w_count;
    int out_win_off;
};

__device__ __forceinline__ int find_seg_by_block(const SegDesc *segs, int n_segs, int gb) {
    int a = 0, z = n_segs;
    while (a + 1 < z) {
        int m = (a + z) >> 1;
        if (segs[m].b_off <= gb) a = m; else z = m;
    }
    return a;
}

__device__ __forceinline__ int find_seg_by_win(const SegDesc *segs, int n_segs, int gw) {
    int a = 0, z = n_segs;
    while (a + 1 < z) {
        int m = (a + z) >> 1;
        if (segs[m].out_win_off <= gw) a = m; else z = m;
    }
    return a;
}

extern "C" __global__ void __launch_bounds__(S_TPB) k_m_summ(
    const u16 *__restrict__ raw_base, const SegDesc *__restrict__ segs, int n_segs, int total_nb,
    int H, int Wf, int Hf, Evt3State *__restrict__ summ
) {
    __shared__ Evt3State sw[65];
    int gb = (int)blockIdx.x;
    if (gb >= total_nb) return;
    int s_idx = find_seg_by_block(segs, n_segs, gb);
    const SegDesc &sd = segs[s_idx];
    int lb = gb - sd.b_off;
    if (lb < 0 || lb >= sd.nb) return;
    const u16 *words = raw_base + sd.raw_off_words;
    i64 nw = sd.nw;
    i64 b0 = (i64)lb * S_WPB;
    if (b0 >= nw) {
        if (threadIdx.x == 0) summ[gb] = e3_id();
        return;
    }
    u16 w[10];
    i64 i0 = b0 + (i64)threadIdx.x * S_WPT;
    int nv = load8(words, nw, i0, w);
    Evt3State s = e3_id();
#pragma unroll
    for (int k = 0; k < S_WPT; ++k) {
        if (k < nv) e3_step(s, w[k], w[k + 1], w[k + 2], (int)min(3LL, nw - (i0 + k)), H, Wf, Hf);
    }
    block_excl_e3<S_TPB / 32>(s, sw);
    if (threadIdx.x == 0) summ[gb] = sw[64];
}

extern "C" __global__ void __launch_bounds__(S_SCAN) k_m_scan(
    const SegDesc *__restrict__ segs, int n_segs,
    const Evt3State *__restrict__ summ, Evt3State *__restrict__ bpre,
    i64 *__restrict__ blk_ts, i64 *__restrict__ blk_te,
    u32 *__restrict__ err_flags, u64 *__restrict__ ev_total
) {
    __shared__ Evt3State sw[65];
    int s_idx = (int)blockIdx.x;
    if (s_idx >= n_segs) return;
    const SegDesc &sd = segs[s_idx];
    int nb = sd.nb;
    if (nb <= 0) return;
    const Evt3State *s_summ = summ + sd.b_off;
    Evt3State *s_bpre = bpre + sd.b_off;
    i64 *s_ts = blk_ts + sd.b_off;
    i64 *s_te = blk_te + sd.b_off;
    int tid = threadIdx.x;
    i64 shift = sd.shift;
    Evt3State run_tile = sd.carry_in;
    for (int base = 0; base < nb; base += S_SCAN) {
        int c = base + tid;
        Evt3State v = (c < nb) ? s_summ[c] : e3_id();
        Evt3State ex = block_excl_e3<S_SCAN / 32>(v, sw);
        if (c < nb) {
            Evt3State r = e3_compose(run_tile, ex);
            s_bpre[c] = r;
            s_ts[c] = state_t(r, shift);
            r = e3_compose(r, v);
            s_te[c] = state_t(r, shift);
        }
        run_tile = e3_compose(run_tile, sw[64]);
        __syncthreads();
    }
    if (tid == 0) {
        u32 bad = run_tile.flags & (8u | 32u | 64u);
        if (bad) atomicOr(err_flags, bad);
        if (run_tile.ev0) atomicAdd((unsigned long long *)ev_total, (unsigned long long)run_tile.ev0);
    }
}

extern "C" __global__ void __launch_bounds__(S_TPB) k_m_bounds(
    const u16 *__restrict__ raw_base, const SegDesc *__restrict__ segs, int n_segs, int total_wins,
    const Evt3State *__restrict__ summ, const Evt3State *__restrict__ bpre,
    const i64 *__restrict__ blk_ts, const i64 *__restrict__ blk_te,
    i64 L, int closed, int H, int W, WinRange *__restrict__ wr
) {
    __shared__ Evt3State sw[65];
    __shared__ i64 red[S_TPB / 32];
    int gw = (int)blockIdx.x;
    if (gw >= total_wins) return;
    int s_idx = find_seg_by_win(segs, n_segs, gw);
    const SegDesc &sd = segs[s_idx];
    int wi = gw - sd.out_win_off;
    if (wi < 0 || wi >= sd.w_count) return;
    int nb = sd.nb;
    if (nb <= 0) {
        if (threadIdx.x == 0) {
            wr[gw].lo = 0; wr[gw].hi = -1; wr[gw].rcp = 0ull; wr[gw].b0 = 1; wr[gw].b1 = 0;
        }
        return;
    }
    const u16 *words = raw_base + sd.raw_off_words;
    i64 nw = sd.nw;
    const Evt3State *s_summ = summ + sd.b_off;
    const Evt3State *s_bpre = bpre + sd.b_off;
    const i64 *s_ts = blk_ts + sd.b_off;
    const i64 *s_te = blk_te + sd.b_off;
    i64 gwf = sd.w_first + wi;
    i64 start_w = win_start(sd.ends, gwf, L, closed);
    i64 end_w = win_end(sd.ends, gwf, L);
    int a = 0, z = nb;
    while (a < z) {
        int m = (a + z) >> 1;
        if (s_te[m] >= start_w) z = m; else a = m + 1;
    }
    int b0 = a;
    a = 0; z = nb;
    while (a < z) {
        int m = (a + z) >> 1;
        if (s_ts[m] > end_w) z = m; else a = m + 1;
    }
    int b1 = a - 1;
    if (b0 >= nb || b1 < b0) {
        if (threadIdx.x == 0) {
            wr[gw].lo = 0; wr[gw].hi = -1; wr[gw].rcp = 0ull; wr[gw].b0 = 1; wr[gw].b1 = 0;
        }
        return;
    }
    i64 lo = IMAX;
    int bf = 1;
    for (int b = b0; b <= b1; ++b) {
        if ((s_summ[b].flags & 16u) == 0u) continue;
        i64 tmin, tmax;
        eval_block_minmax(words, nw, b, s_bpre[b], sd.shift, H, W, start_w, end_w, tmin, tmax, sw);
        i64 mn = block_reduce_min(tmin, red);
        if (mn != IMAX) { lo = mn; bf = b; break; }
    }
    if (lo == IMAX) {
        if (threadIdx.x == 0) {
            wr[gw].lo = 0; wr[gw].hi = -1; wr[gw].rcp = 0ull; wr[gw].b0 = 1; wr[gw].b1 = 0;
        }
        return;
    }
    i64 hi = IMIN;
    int bl = bf;
    for (int b = b1; b >= bf; --b) {
        if ((s_summ[b].flags & 16u) == 0u) continue;
        i64 tmin, tmax;
        eval_block_minmax(words, nw, b, s_bpre[b], sd.shift, H, W, start_w, end_w, tmin, tmax, sw);
        i64 mx = block_reduce_max(tmax, red);
        if (mx != IMIN) { hi = mx; bl = b; break; }
    }
    if (threadIdx.x == 0) {
        i64 span = max(hi - lo, 1LL);
        u64 rcp = (span >= 2LL) ? ((~0ull) / (u64)span + 1ull) : 0ull;
        wr[gw].lo = lo; wr[gw].hi = hi; wr[gw].rcp = rcp; wr[gw].b0 = bf; wr[gw].b1 = bl;
    }
}

extern "C" __global__ void __launch_bounds__(S_TPB) k_m_decode(
    const u16 *__restrict__ raw_base, const SegDesc *__restrict__ segs, int n_segs, int total_nb,
    const Evt3State *__restrict__ summ, const Evt3State *__restrict__ bpre,
    const i64 *__restrict__ blk_ts, const i64 *__restrict__ blk_te,
    const WinRange *__restrict__ wr, i64 L, int closed, int H, int W, int Ho, int Wo, int f_signed,
    int bins, u32 cutoff, unsigned char *__restrict__ out, u32 *__restrict__ ovf_cnt, u32 *__restrict__ ovf_list,
    u32 *__restrict__ carry_cnt, u32 *__restrict__ carry_list
) {
    __shared__ Evt3State sw[65];
    __shared__ int s_wa, s_wb, s_fast_bin;
    int gb = (int)blockIdx.x;
    if (gb >= total_nb) return;
    int s_idx = find_seg_by_block(segs, n_segs, gb);
    const SegDesc &sd = segs[s_idx];
    int lb = gb - sd.b_off;
    if (lb < 0 || lb >= sd.nb || sd.w_count <= 0) return;
    i64 win_bytes = 2LL * (i64)bins * (i64)Ho * (i64)Wo;
    unsigned char *seg_out = out + (i64)sd.out_win_off * win_bytes;
    decode_block_impl<true>(
        raw_base + sd.raw_off_words, sd.nw, summ + sd.b_off, bpre + sd.b_off, blk_ts + sd.b_off, blk_te + sd.b_off,
        lb, sd.shift, sd.ends, sd.w_first, sd.w_count, wr + sd.out_win_off, L, closed, H, W, Ho, Wo, f_signed,
        bins, cutoff, seg_out, (u32 *)out, ovf_cnt, ovf_list, carry_cnt, carry_list, sw, s_wa, s_wb, s_fast_bin
    );
}



extern "C" __global__ void __launch_bounds__(S_SCAN) k_s_scan_p1(
    const Evt3State *__restrict__ summ, Evt3State *__restrict__ bpre,
    Evt3State *__restrict__ tile_tot, int nb
) {
    __shared__ Evt3State sw[65];
    int g = (int)blockIdx.x * S_SCAN + (int)threadIdx.x;
    Evt3State s = (g < nb) ? summ[g] : e3_id();
    Evt3State ex = block_excl_e3<S_SCAN / 32>(s, sw);
    if (g < nb) bpre[g] = ex;
    if (threadIdx.x == 0) tile_tot[blockIdx.x] = sw[64];
}

extern "C" __global__ void __launch_bounds__(128) k_s_scan_p2(
    const Evt3State *__restrict__ tile_tot, Evt3State *__restrict__ tile_pre,
    int nt, const Evt3State *__restrict__ carry_in, Evt3State *__restrict__ bpre, int nb
) {
    __shared__ Evt3State sw[65];
    int tid = (int)threadIdx.x;
    Evt3State a = (tid < nt) ? tile_tot[tid] : e3_id();
    Evt3State ex = block_excl_e3<4>(a, sw);
    Evt3State cin = *carry_in;
    if (tid < nt) tile_pre[tid] = e3_compose(cin, ex);
    if (tid == 0) bpre[nb] = e3_compose(cin, sw[64]);
}

extern "C" __global__ void __launch_bounds__(S_SCAN) k_s_scan_p3(
    const Evt3State *__restrict__ summ, Evt3State *__restrict__ bpre,
    const Evt3State *__restrict__ tile_pre, i64 *__restrict__ blk_ts, i64 *__restrict__ blk_te,
    int nb, i64 shift
) {
    int g = (int)blockIdx.x * S_SCAN + (int)threadIdx.x;
    if (g >= nb) return;
    Evt3State run = e3_compose(tile_pre[blockIdx.x], bpre[g]);
    bpre[g] = run;
    blk_ts[g] = state_t(run, shift);
    run = e3_compose(run, summ[g]);
    blk_te[g] = state_t(run, shift);
}

extern "C" __global__ void __launch_bounds__(1) k_s_scan_fin(
    const Evt3State *__restrict__ bpre, const i64 *__restrict__ blk_te, int nb,
    Evt3State *__restrict__ carry_out, i64 shift, const i64 *__restrict__ ends, i64 n_ends,
    i64 w_next, i64 L, int closed, int is_eof, i64 prev_tail_ev, ChunkStatus *__restrict__ status
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    Evt3State fin = bpre[nb];
    i64 t_end = state_t(fin, shift);
    i64 total_ev = (i64)fin.ev0;
    i64 new_ev = total_ev - prev_tail_ev;
    i64 wr = w_next;
    if (is_eof) {
        if (ends) {
            wr = n_ends;
        } else {
            wr = (total_ev > 0 || w_next > 0) ? (t_end >= 0 ? (t_end / L + 1) : 0) : 0;
            if (wr < w_next) wr = w_next;
        }
    } else {
        if (ends) {
            i64 a = w_next, z = n_ends;
            while (a < z) {
                i64 m = (a + z) >> 1;
                if (ends[m] < t_end) a = m + 1; else z = m;
            }
            wr = a;
        } else {
            wr = t_end > 0 ? (t_end / L) : 0;
            if (wr < w_next) wr = w_next;
        }
    }
    int bk = nb;
    i64 tail_ev = 0;
    if (!is_eof) {
        bool more = ends ? (wr < n_ends) : true;
        if (more) {
            i64 need_t = win_start(ends, wr, L, closed);
            int a = 0, z = nb;
            while (a < z) {
                int m = (a + z) >> 1;
                if (blk_te[m] >= need_t) z = m; else a = m + 1;
            }
            bk = a;
            if (bk > 0) --bk;
            tail_ev = total_ev - (i64)bpre[bk].ev0;
        }
    }
    Evt3State cout = bpre[bk];
    cout.first_th = cout.last_th;
    cout.first_tl = -1;
    cout.ev0 = 0u;
    cout.ev1 = 0u;
    cout.flags = (cout.flags & (1u | 2u)) | 4u;
    cout.pad = 0u;
    *carry_out = cout;
    status->t_end = t_end;
    status->events = new_ev;
    status->tail_events = tail_ev;
    status->w_ready = wr;
    status->b_keep = bk;
    status->flags = fin.flags;
}
