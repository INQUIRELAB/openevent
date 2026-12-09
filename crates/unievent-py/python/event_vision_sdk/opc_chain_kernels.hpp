#pragma once
#include "opc_chain_rt.hpp"

template <class Spec>
struct FusedWinRunner {
    static constexpr int W = Spec::W;
    static constexpr int H = Spec::H;
    static constexpr int X0 = Spec::X0;
    static constexpr int Y0 = Spec::Y0;
    static constexpr int X1 = Spec::X1;
    static constexpr int Y1 = Spec::Y1;
    static constexpr int MID_W = Spec::MID_W;
    static constexpr int MID_H = Spec::MID_H;
    static constexpr int OUT_W = Spec::OUT_W;
    static constexpr int OUT_H = Spec::OUT_H;
    static constexpr size_t OUT_HW = (size_t)OUT_W * (size_t)OUT_H;
    static constexpr int STRIDE = MID_W + 2;
    static constexpr size_t PAD_N = (size_t)(MID_H + 2) * (size_t)STRIDE;
    static constexpr int POL_MASK = Spec::POL_MASK;
    static constexpr int DENOISE = Spec::DENOISE;
    static constexpr i64 DENOISE_DT = Spec::DENOISE_DT;
    static constexpr int POST_FLIP_X = Spec::POST_FLIP_X;
    static constexpr int POST_FLIP_Y = Spec::POST_FLIP_Y;
    static constexpr int POST_INV_POL = Spec::POST_INV_POL;
    static constexpr int SINK = Spec::SINK;
    static constexpr int BINS = Spec::BINS;
    static constexpr int VEC_CONTIG = Spec::VEC_CONTIG;
    static constexpr int USE_D16 = (DENOISE != 0 && DENOISE_DT > 0 && DENOISE_DT <= 8192) ? 1 : 0;
    static constexpr int SINGLE_PLANE = (POL_MASK == 1 || POL_MASK == 2) ? 1 : 0;
    static constexpr int KEEP_ALL = (POL_MASK == 3 && X0 == 0 && X1 == W && Y0 == 0 && Y1 == H) ? 1 : 0;
    static constexpr size_t ACTIVE_PLANE_OFF = (POL_MASK == 2) ? (POST_INV_POL ? OUT_HW : 0)
                                             : (POL_MASK == 1 ? (POST_INV_POL ? 0 : OUT_HW) : 0);
    static constexpr float CONST_SGN = (POL_MASK == 2) ? (POST_INV_POL ? -1.0f : 1.0f)
                                     : (POST_INV_POL ? 1.0f : -1.0f);
    static constexpr int LAYOUT_TAG = (SINK << 16) | (BINS << 8) | (SINGLE_PLANE << 4) | (ACTIVE_PLANE_OFF ? 1 : 0);

    static const std::vector<float> &cached_tsurf_lut(double tau_ms, int cap) {
        static double s_tau = -1.0;
        static int s_cap = 0;
        static std::vector<float> s_lut;
        if (s_tau != tau_ms || s_cap < cap) {
            s_tau = tau_ms;
            s_cap = cap;
            s_lut.resize((size_t)cap);
            double inv = 0.001 / tau_ms;
            for (int a = 0; a < cap; ++a) s_lut[(size_t)a] = (float)std::exp(-((double)a * inv));
        }
        return s_lut;
    }

    struct VoxLut {
        double win_ms = -1.0;
        int cap = 0;
        std::vector<float> f0;
        std::vector<float> f1;
        std::vector<u8> lo;
        std::vector<u8> flags;
    };

    static const VoxLut *cached_vox_lut(double win_ms) {
        if (win_ms <= 0.0 || win_ms > 65.0) return nullptr;
        static VoxLut s_vl;
        if (s_vl.win_ms != win_ms) {
            int cap = (int)std::ceil(win_ms * 1000.0) + 2;
            s_vl.win_ms = win_ms;
            s_vl.cap = cap;
            s_vl.f0.resize((size_t)cap);
            s_vl.f1.resize((size_t)cap);
            s_vl.lo.resize((size_t)cap);
            s_vl.flags.resize((size_t)cap);
            for (int a = 0; a < cap; ++a) {
                double age = (double)a * 0.001;
                if (age > win_ms || age < 0.0) {
                    s_vl.flags[(size_t)a] = 0;
                    s_vl.lo[(size_t)a] = 0;
                    s_vl.f0[(size_t)a] = 0.0f;
                    s_vl.f1[(size_t)a] = 0.0f;
                } else {
                    double pos = (BINS == 1) ? 0.0 : (1.0 - age / win_ms) * (double)(BINS - 1);
                    int lo = (int)pos;
                    double uw = pos - (double)lo;
                    float u = (float)uw;
                    s_vl.lo[(size_t)a] = (u8)lo;
                    u8 fl = 1;
                    if (lo >= 0 && lo < BINS) fl |= 2;
                    if (uw != 0.0 && lo + 1 < BINS) fl |= 4;
                    s_vl.flags[(size_t)a] = fl;
                    s_vl.f0[(size_t)a] = SINGLE_PLANE ? (CONST_SGN * (1.0f - u)) : (1.0f - u);
                    s_vl.f1[(size_t)a] = SINGLE_PLANE ? (CONST_SGN * u) : u;
                }
            }
        }
        return &s_vl;
    }

    static inline void clear_prev_out(ChWorkerState *st, float *out, int reuse) {
        if (!reuse) {
            memset(out, 0, (size_t)(SINK == 0 ? 2 : BINS) * OUT_HW * sizeof(float));
            st->prev_ndirty = 0;
            st->prev_vox_used_ev = 0;
            st->prev_blk_mode = 0;
            st->prev_blk_words = 0;
            return;
        }
        if (st->prev_blk_mode == 1) {
            float *op = SINGLE_PLANE ? (out + ACTIVE_PLANE_OFF) : out;
            const size_t N_PTS = SINGLE_PLANE ? OUT_HW : (2 * OUT_HW);
            u64 *pb = st->prev_blk_dirty;
            size_t nw = st->prev_blk_words;
            const __m512 vz = _mm512_setzero_ps();
            for (size_t wi = 0; wi < nw; ++wi) {
                u64 pm = pb[wi];
                if (!pm) continue;
                pb[wi] = 0;
                do {
                    unsigned bit = (unsigned)__builtin_ctzll(pm); pm &= pm - 1;
                    size_t bq = (wi * 64 + bit) * 32;
                    if (__builtin_expect(bq + 32 <= N_PTS, 1)) {
                        _mm512_storeu_ps(op + bq, vz);
                        _mm512_storeu_ps(op + bq + 16, vz);
                    } else if (bq < N_PTS) {
                        memset(op + bq, 0, (N_PTS - bq) * sizeof(float));
                    }
                } while (pm);
            }
            st->prev_blk_mode = 0;
            st->prev_blk_words = 0;
            st->prev_ndirty = 0;
            st->prev_vox_used_ev = 0;
            return;
        }
        if (st->prev_blk_mode == 2) {
            u64 *pb = st->prev_blk_dirty;
            size_t nbw = st->prev_blk_words;
            const __m512 vz = _mm512_setzero_ps();
            for (int b = 0; b < BINS; ++b) {
                float *ob = out + (size_t)b * OUT_HW;
                u64 *pbb = pb + (size_t)b * nbw;
                for (size_t wi = 0; wi < nbw; ++wi) {
                    u64 pm = pbb[wi];
                    if (!pm) continue;
                    pbb[wi] = 0;
                    do {
                        unsigned bit = (unsigned)__builtin_ctzll(pm); pm &= pm - 1;
                        size_t bq = (wi * 64 + bit) * 64;
                        if (__builtin_expect(bq + 64 <= OUT_HW, 1)) {
                            _mm512_storeu_ps(ob + bq, vz);
                            _mm512_storeu_ps(ob + bq + 16, vz);
                            _mm512_storeu_ps(ob + bq + 32, vz);
                            _mm512_storeu_ps(ob + bq + 48, vz);
                        } else if (bq < OUT_HW) {
                            memset(ob + bq, 0, (OUT_HW - bq) * sizeof(float));
                        }
                    } while (pm);
                }
            }
            st->prev_blk_mode = 0;
            st->prev_blk_words = 0;
            st->prev_ndirty = 0;
            st->prev_vox_used_ev = 0;
            return;
        }
        if constexpr (SINK == 0) {
            size_t nd = st->prev_ndirty;
            if (nd == 0) return;
            const u32 *d = st->dirty;
            float *op = SINGLE_PLANE ? (out + ACTIVE_PLANE_OFF) : out;
            size_t lim = OUT_HW / 6;
            if (nd < lim) {
                for (size_t k = 0; k < nd; ++k) op[d[k]] = 0.0f;
            } else {
                memset(op, 0, (SINGLE_PLANE ? OUT_HW : 2 * OUT_HW) * sizeof(float));
            }
            st->prev_ndirty = 0;
            return;
        }
        if (st->prev_vox_used_ev) {
            size_t tot = 0;
            for (int b = 0; b < BINS; ++b)
                if (st->prev_b1[b] > st->prev_b0[b]) tot += st->prev_b1[b] - st->prev_b0[b];
            if (tot == 0) {
                st->prev_vox_used_ev = 0;
                st->prev_ndirty = 0;
                return;
            }
            if (tot >= (size_t)BINS * OUT_HW / 3) {
                memset(out, 0, (size_t)BINS * OUT_HW * sizeof(float));
            } else {
                const u32 *ep = st->ev_pix;
                if (st->prev_vox_single) {
                    for (int b = 0; b < BINS; ++b) {
                        size_t s0 = st->prev_b0[b], s1 = st->prev_b1[b];
                        if (s0 < s1) {
                            float *ob = out + (size_t)b * OUT_HW;
                            for (size_t k = s0; k < s1; ++k) ob[ep[k]] = 0.0f;
                        }
                    }
                } else {
                    for (int b = 0; b < BINS; ++b) {
                        size_t s0 = st->prev_b0[b], s1 = st->prev_b1[b];
                        if (s0 < s1) {
                            float *ob = out + (size_t)b * OUT_HW;
                            for (size_t k = s0; k < s1; ++k) ob[ep[k] >> 1] = 0.0f;
                        }
                    }
                }
            }
            st->prev_vox_used_ev = 0;
            st->prev_ndirty = 0;
            return;
        }
        size_t nd = st->prev_ndirty;
        if (nd == 0) return;
        const u32 *d = st->dirty;
        if (nd < OUT_HW / 4) {
            for (size_t k = 0; k < nd; ++k) {
                u32 c = d[k];
                for (int b = 0; b < BINS; ++b) out[(size_t)b * OUT_HW + c] = 0.0f;
            }
        } else {
            memset(out, 0, (size_t)BINS * OUT_HW * sizeof(float));
        }
        st->prev_ndirty = 0;
    }

    static inline void bump_epochs(ChWorkerState *st, i64 win_span, int need_d32, int need_s32, u32 &d_ep, u32 &s_ep) {
        u32 d_step = (u32)(win_span + DENOISE_DT + 8192);
        if constexpr (DENOISE != 0) {
            if (need_d32) {
                ch_worker_ensure_denoise(st, PAD_N + 32);
                if (st->denoise_epoch == 0 || (u64)st->denoise_epoch + (u64)d_step > 0xE0000000ULL) {
                    memset(st->denoise_ts, 0, (PAD_N + 32) * sizeof(u32));
                    d_ep = (u32)(DENOISE_DT + 4097);
                } else {
                    d_ep = st->denoise_epoch;
                }
                st->denoise_epoch = d_ep + d_step;
            } else {
                d_ep = 0;
            }
        } else {
            d_ep = 0;
        }
        if (need_s32) {
            size_t sn = (SINK == 0) ? ((SINGLE_PLANE ? OUT_HW : 2 * OUT_HW) + 32) : (OUT_HW + 32);
            ch_worker_ensure_dirty(st, sn);
            ch_worker_ensure_surf(st, sn);
            u32 s_step = (u32)(win_span + 16384);
            if (st->surf_epoch == 0 || (u64)st->surf_epoch + (u64)s_step > 0xE0000000ULL) {
                memset(st->surf_ts, 0, sn * sizeof(u32));
                s_ep = 16;
            } else {
                s_ep = st->surf_epoch;
            }
            st->surf_epoch = s_ep + s_step;
        } else {
            s_ep = 0;
        }
    }

    static inline i64 find_window_tref_stateless(
        const u16 *w, i64 n_total, i64 a, i64 b, const ChainEnt &e, i64 T0, i64 T1)
    {
        i64 loops = e.loops, base = e.base, low = e.low; int prev = e.hv, g = e.g;
        int orig_rv = e.has_y && ((e.y_word >> 12) == 0) && ((e.y_word & 0xFFFu) < (u32)H);
        u32 yv = e.has_y ? (e.y_word & 0xFFFu) : 0;
        int y_ok = orig_rv && ((int)yv >= Y0 && (int)yv < Y1);
        int hasvb = e.has_vb; u32 vbc = e.vb_word & 0xFFFu;
        i64 tt = base + low;
        i64 tref = CH_IMIN;
        i64 i = a;
        while (i < b) {
            u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
            if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); yv = c; y_ok = orig_rv && ((int)c >= Y0 && (int)c < Y1); ++i; }
            else if (ty == 2) {
                if (y_ok && tt >= T0 && tt < T1) {
                    int x = (int)(c & 0x7FFu), p = (int)((c >> 11) & 1u);
                    if (x >= X0 && x < X1 && ((POL_MASK >> p) & 1)) { if (tt > tref) tref = tt; }
                } ++i;
            } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
            else if (ty == 4 && i + 2 < n_total && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                if (orig_rv) {
                    int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                    int p = (int)((vbc >> 11) & 1u);
                    if (hasvb && y_ok && ((POL_MASK >> p) & 1) && tt >= T0 && tt < T1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) {
                        u32 m = ch_vec_mask_at(w, i, n_total);
                        if (bx < X0) m &= ~((1u << (X0 - bx)) - 1u);
                        if (bx + 32 > X1) m &= ((X1 - bx >= 32) ? 0xFFFFFFFFu : ((1u << (X1 - bx)) - 1u));
                        if (m && tt > tref) tref = tt;
                    }
                } i += 3;
            } else if (ty == 6) { low = c; tt = base + low; ++i; }
            else if (ty == 8) {
                int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
                base = (loops << 24) | ((i64)hv << 12); tt = base + low;
                if (base >= T1 + 4096) break;
                ++i;
            } else ++i;
        }
        return tref;
    }

    template <int TRACK_DIRTY = 1>
    static inline int run_rev_tsurf_segments(
        const ChainIndexC *idx, i64 j0, i64 j1, i64 T0, i64 T1,
        double tau_ms, const float *exp_lut, int lut_cap,
        ChWorkerState *st, float *out, int reuse,
        i64 *tref_out, i64 hor_guard_min_t = CH_IMIN, i64 hor_guard_us = 0)
    {
        if constexpr (SINK != 0 || DENOISE != 0) return -1;
        const u16 *w = idx->w;
        const i64 n_total = idx->n;
        const int full_win = (T0 == CH_IMIN && T1 == CH_IMAX);
        const size_t N_PTS = SINGLE_PLANE ? OUT_HW : (2 * OUT_HW);
        const size_t seen_words = (N_PTS + 63) / 32;
        ch_worker_ensure_seen(st, seen_words + 4);
        ch_worker_ensure_rev_tok(st, (size_t)idx->seg * 2 + 128);
        if constexpr (TRACK_DIRTY) ch_worker_ensure_dirty(st, N_PTS + 64);
        u32 *seen = st->seen_bits;
        ChRevTok *tok = st->rev_tok;
        u32 *dirty = st->dirty;
        size_t ndirty = 0;
        const size_t dirty_lim = OUT_HW / 6;
        float *op = SINGLE_PLANE ? (out + ACTIVE_PLANE_OFF) : out;
        const double inv = 0.001 / tau_ms;
        const u32 lcap = (u32)lut_cap;
        const i64 age_zero_i64 = (i64)std::ceil(105.0 * tau_ms * 1000.0);
        const u32 age_zero = (u32)std::min<i64>(4000000000LL, age_zero_i64);

        const __m512i z2 = _mm512_set1_epi16(2), z3 = _mm512_set1_epi16(3);
        const __m512i z4 = _mm512_set1_epi16(4), z5 = _mm512_set1_epi16(5), z6 = _mm512_set1_epi16(6), z8 = _mm512_set1_epi16(8);
        const __m512i zH = _mm512_set1_epi16((short)H), z2047 = _mm512_set1_epi16(2047), z4095 = _mm512_set1_epi16(4095);
        const __m512i zX0 = _mm512_set1_epi16((short)X0), zX1 = _mm512_set1_epi16((short)X1);
        const __m512i zY0 = _mm512_set1_epi16((short)Y0), zY1 = _mm512_set1_epi16((short)Y1);
        const __m512i z0x800 = _mm512_set1_epi16(0x800);
        const __m512i sh0 = _mm512_load_si512(CH_LUTS.sh[0]), sh1 = _mm512_load_si512(CH_LUTS.sh[1]);
        const __m512i sh2 = _mm512_load_si512(CH_LUTS.sh[2]), sh3 = _mm512_load_si512(CH_LUTS.sh[3]);
        const __m512i sh4 = _mm512_load_si512(CH_LUTS.sh[4]);
        const __m512i iota16 = _mm512_load_si512(CH_LUTS.iota);
        const __m512i v2047_32 = _mm512_set1_epi32(2047);
        const __m512i v0x800_32 = _mm512_set1_epi32(0x800);
        const __m512i vX0_32 = _mm512_set1_epi32(X0), vY0_32 = _mm512_set1_epi32(Y0);
        const __m512i vWm1_32 = _mm512_set1_epi32(OUT_W - 1), vHm1_32 = _mm512_set1_epi32(OUT_H - 1);
        const __m512i vOW_32 = _mm512_set1_epi32(OUT_W), vOHW_32 = _mm512_set1_epi32((int)OUT_HW);
        const __m512i v1_32 = _mm512_set1_epi32(1), v31_32 = _mm512_set1_epi32(31), vneg1_32 = _mm512_set1_epi32(-1);

        i64 tref = CH_IMIN;
        int cleared = 0;

        auto push_scalar_if_unseen = [&](int x_raw, int y_raw, int p_raw, i64 tev, size_t &ntok, int filter_seen) {
            int xm = x_raw - X0, ym = y_raw - Y0, pm = p_raw;
            int xo = POST_FLIP_X ? (OUT_W - 1 - xm) : xm;
            int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
            int po = POST_INV_POL ? (pm ^ 1) : pm;
            u32 q = SINGLE_PLANE ? (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo)
                                 : (u32)((po ? 0 : OUT_HW) + (size_t)yo * (size_t)OUT_W + (size_t)xo);
            if (!filter_seen || !(seen[q >> 5] & (1u << (q & 31)))) {
                tok[ntok++] = {tev, q, 0u};
            }
        };

        auto push_vec32_if_unseen = [&](int bx_raw, int y_raw, int p_raw, u32 m, i64 tev, size_t &ntok, int filter_seen) {
            if (!m) return;
            if (bx_raw >= X0 && bx_raw + 32 <= X1) {
                int bxm = bx_raw - X0, ym = y_raw - Y0, pm = p_raw;
                int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                int po = POST_INV_POL ? (pm ^ 1) : pm;
                int bxo = POST_FLIP_X ? (OUT_W - 32 - bxm) : bxm;
                u32 bidx = SINGLE_PLANE ? (u32)((size_t)yo * (size_t)OUT_W + (size_t)bxo)
                                        : (u32)((po ? 0 : OUT_HW) + (size_t)yo * (size_t)OUT_W + (size_t)bxo);
                u32 sw = 0;
                if (filter_seen) {
                    u32 wi = bidx >> 5, sh = bidx & 31;
                    sw = sh ? (u32)((((u64)seen[wi + 1] << 32) | (u64)seen[wi]) >> sh) : seen[wi];
                    if (sw == 0xFFFFFFFFu) return;
                }
                u32 mo = POST_FLIP_X ? ch_bitrev32(m) : m;
                u32 newly = mo & ~sw;
                if (newly) tok[ntok++] = {tev, bidx | 0x80000000u, newly};
            } else {
                u32 mc = m;
                if (bx_raw < X0) mc &= ~((1u << (X0 - bx_raw)) - 1u);
                if (bx_raw + 32 > X1) mc &= ((X1 - bx_raw >= 32) ? 0xFFFFFFFFu : ((1u << (X1 - bx_raw)) - 1u));
                while (mc) {
                    unsigned bit = (unsigned)__builtin_ctz(mc); mc &= mc - 1;
                    push_scalar_if_unseen(bx_raw + (int)bit, y_raw, p_raw, tev, ntok, filter_seen);
                }
            }
        };

        auto simd_sng_check16 = [&](__m256i x16, __m256i y16, u32 k, __m512i &vidx_out) -> u32 {
            __mmask16 km = (__mmask16)((1u << k) - 1u);
            __m512i xv = _mm512_cvtepu16_epi32(x16);
            __m512i vx32 = _mm512_and_si512(xv, v2047_32);
            __m512i vy32 = _mm512_cvtepu16_epi32(y16);
            if constexpr (X0 > 0) vx32 = _mm512_sub_epi32(vx32, vX0_32);
            if constexpr (Y0 > 0) vy32 = _mm512_sub_epi32(vy32, vY0_32);
            if constexpr (POST_FLIP_X) vx32 = _mm512_sub_epi32(vWm1_32, vx32);
            if constexpr (POST_FLIP_Y) vy32 = _mm512_sub_epi32(vHm1_32, vy32);
            __m512i vidx = _mm512_add_epi32(_mm512_mullo_epi32(vy32, vOW_32), vx32);
            if constexpr (!SINGLE_PLANE) {
                __mmask16 mp = _mm512_test_epi32_mask(xv, v0x800_32);
                __mmask16 add_hw = POST_INV_POL ? mp : (__mmask16)(~mp);
                vidx = _mm512_mask_add_epi32(vidx, add_hw, vidx, vOHW_32);
            }
            vidx_out = vidx;
            __m512i vword = _mm512_srli_epi32(vidx, 5);
            __m512i vbit = _mm512_sllv_epi32(v1_32, _mm512_and_si512(vidx, v31_32));
            __m512i vseen = _mm512_mask_i32gather_epi32(vneg1_32, km, vword, seen, 4);
            return (u32)_mm512_mask_testn_epi32_mask(km, vseen, vbit);
        };

        auto commit_toks = [&](size_t ntok) -> int {
            for (size_t k = ntok; k > 0; --k) {
                const ChRevTok &tk = tok[k - 1];
                if (__builtin_expect(tk.t > tref, 0)) return -1;
                u32 age = (u32)(tref - tk.t);
                if (!(tk.idx_flag & 0x80000000u)) {
                    u32 q = tk.idx_flag;
                    u32 wi = q >> 5, bit = 1u << (q & 31);
                    if (!(seen[wi] & bit)) {
                        seen[wi] |= bit;
                        op[q] = (age < lcap) ? exp_lut[age] : (age >= age_zero ? 0.0f : (float)std::exp(-((double)age * inv)));
                        if constexpr (TRACK_DIRTY) {
                            if (ndirty < dirty_lim) dirty[ndirty++] = q;
                            else ndirty = N_PTS;
                        }
                    }
                } else {
                    u32 bidx = tk.idx_flag & 0x7FFFFFFFu;
                    u32 wi = bidx >> 5, sh = bidx & 31;
                    u32 sw = sh ? (u32)((((u64)seen[wi + 1] << 32) | (u64)seen[wi]) >> sh) : seen[wi];
                    u32 rem = tk.mask & ~sw;
                    if (rem) {
                        if (!sh) {
                            seen[wi] |= rem;
                        } else {
                            u64 sb = ((u64)rem) << sh;
                            seen[wi] |= (u32)sb;
                            seen[wi + 1] |= (u32)(sb >> 32);
                        }
                        float val = (age < lcap) ? exp_lut[age] : (age >= age_zero ? 0.0f : (float)std::exp(-((double)age * inv)));
                        while (rem) {
                            unsigned bit = (unsigned)__builtin_ctz(rem); rem &= rem - 1;
                            op[bidx + bit] = val;
                            if constexpr (TRACK_DIRTY) {
                                if (ndirty < dirty_lim) dirty[ndirty++] = bidx + bit;
                                else ndirty = N_PTS;
                            }
                        }
                    }
                }
            }
            return 0;
        };

        for (i64 j = j1 - 1; j >= j0; --j) {
            if (tref != CH_IMIN) {
                i64 t_hi = (j + 1 < idx->nseg && idx->segt[j + 1] != CH_IMIN) ? (idx->segt[j + 1] + 4096) : CH_IMAX;
                if (t_hi != CH_IMAX && tref - t_hi >= age_zero_i64) break;
            }
            if (!full_win && j + 1 < idx->nseg && idx->segt[j + 1] != CH_IMIN && idx->segt[j + 1] + 4096 < T0) break;

            const ChainEnt &e = idx->ent[j];
            i64 a = idx->f0 + j * idx->seg;
            i64 b = a + idx->seg; if (b > n_total) b = n_total;
            if (a >= b) continue;

            i64 loops = e.loops, base = e.base, low = e.low; int prev = e.hv, g = e.g;
            int orig_rv = e.has_y && ((e.y_word >> 12) == 0) && ((e.y_word & 0xFFFu) < (u32)H);
            u16 y_cur_w = orig_rv ? (u16)(e.y_word & 0xFFFu) : (u16)0xFFFFu;
            int hasvb = e.has_vb; u32 vbc = e.vb_word & 0xFFFu;
            i64 tt = base + low;
            __m512i v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev));

            size_t ntok = 0;
            const int fseen = (tref != CH_IMIN);
            i64 i = a;

            while (i + 32 <= b) {
                if (__builtin_expect(orig_rv && (full_win || (base >= T0 && base + 4095 < T1)), 1)) {
                    __m512i v = _mm512_loadu_si512(w + i);
                    __m512i ty = _mm512_srli_epi16(v, 12);
                    __mmask32 m_8 = _mm512_cmpeq_epi16_mask(ty, z8);
                    __mmask32 m_8_chg = _mm512_mask_cmpneq_epi16_mask(m_8, v, v_hi_w);
                    u32 m_row = (u32)_mm512_cmplt_epi16_mask(ty, z2);
                    u32 bad_orig = m_row & ~(u32)_mm512_cmplt_epi16_mask(v, zH);
                    if (__builtin_expect(!m_8_chg && !bad_orig, 1)) {
                        u32 m_6 = (u32)_mm512_cmpeq_epi16_mask(ty, z6);
                        u32 m_4 = (u32)_mm512_cmpeq_epi16_mask(ty, z4);
                        u32 m_vb = (u32)_mm512_cmpeq_epi16_mask(ty, z3);
                        u16 y_in = y_cur_w, lo_in = (u16)low;
                        if (m_row) y_cur_w = (u16)(w[i + (31u - (unsigned)__builtin_clz(m_row))] & 0xFFFu);
                        if (m_6) { low = (i64)(w[i + (31u - (unsigned)__builtin_clz(m_6))] & 0xFFFu); tt = base + low; }

                        __mmask32 m_sng = _mm512_cmpeq_epi16_mask(ty, z2);
                        if constexpr (POL_MASK == 2) m_sng = _mm512_mask_test_epi16_mask(m_sng, v, z0x800);
                        else if constexpr (POL_MASK == 1) m_sng &= ~_mm512_mask_test_epi16_mask(m_sng, v, z0x800);
                        __m512i vx = _mm512_and_si512(v, z2047);
                        __mmask32 m_ok = _mm512_mask_cmpge_epu16_mask(m_sng, vx, zX0) & _mm512_mask_cmplt_epu16_mask(m_sng, vx, zX1);

                        if (!m_4) {
                            if (m_vb) { hasvb = 1; vbc = w[i + (31u - (unsigned)__builtin_clz(m_vb))] & 0xFFFu; g = 0; }
                            if (!m_ok) { i += 32; continue; }
                            if (!m_row) {
                                if (y_in < (u16)Y0 || y_in >= (u16)Y1) { i += 32; continue; }
                                if (fseen) {
                                    u32 mm = (u32)m_ok;
                                    __m512i v_sel = _mm512_maskz_compress_epi16((__mmask32)mm, v);
                                    __m256i y16_c = _mm256_set1_epi16((short)y_in);
                                    u32 k = (u32)__builtin_popcount(mm);
                                    u32 k0 = k <= 16 ? k : 16;
                                    __m512i vidx0, vidx1;
                                    u32 um0 = simd_sng_check16(_mm512_castsi512_si256(v_sel), y16_c, k0, vidx0);
                                    u32 um1 = (k > 16) ? simd_sng_check16(_mm512_extracti64x4_epi64(v_sel, 1), y16_c, k - 16, vidx1) : 0u;
                                    if (__builtin_expect((um0 | um1) != 0, 0)) {
                                        alignas(64) u32 idxs[32];
                                        _mm512_store_si512(idxs, vidx0);
                                        if (um1) _mm512_store_si512(idxs + 16, vidx1);
                                        u32 um_all = um0 | (um1 << 16);
                                        if (!m_6) {
                                            i64 tev = base + (i64)lo_in;
                                            while (um_all) { unsigned q = (unsigned)__builtin_ctz(um_all); um_all &= um_all - 1; tok[ntok++] = {tev, idxs[q], 0u}; }
                                        } else {
                                            __m512i vlo = ch_prop32(_mm512_and_si512(v, z4095), m_6, lo_in, sh0, sh1, sh2, sh3, sh4);
                                            __m512i lo_sel = _mm512_maskz_compress_epi16((__mmask32)mm, vlo);
                                            alignas(64) u16 los[32]; _mm512_store_si512(los, lo_sel);
                                            while (um_all) { unsigned q = (unsigned)__builtin_ctz(um_all); um_all &= um_all - 1; tok[ntok++] = {base + (i64)los[q], idxs[q], 0u}; }
                                        }
                                    }
                                    i += 32; continue;
                                }
                                u32 mm = (u32)m_ok;
                                while (mm) {
                                    unsigned l = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                                    u32 wd = w[i + l];
                                    u32 m6b = m_6 & ((1u << l) - 1u);
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    push_scalar_if_unseen((int)(wd & 0x7FFu), (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v, ntok, 0);
                                }
                                i += 32; continue;
                            }
                            if (__builtin_expect(i > a, 1)) {
                                __m512i vp1 = _mm512_loadu_si512(w + i - 1);
                                u32 mpy1 = (u32)_mm512_cmplt_epi16_mask(_mm512_srli_epi16(vp1, 12), z2);
                                if (__builtin_expect(((u32)m_ok & ~mpy1) == 0, 1)) {
                                    if constexpr (Y0 > 0 || Y1 < H)
                                        m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vp1, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vp1, zY1);
                                    u32 mm = (u32)m_ok;
                                    if (mm) {
                                        if (fseen) {
                                            __m512i v_sel = _mm512_maskz_compress_epi16((__mmask32)mm, v);
                                            __m512i y_sel = _mm512_maskz_compress_epi16((__mmask32)mm, vp1);
                                            u32 k = (u32)__builtin_popcount(mm);
                                            __m512i vidx0;
                                            u32 um = simd_sng_check16(_mm512_castsi512_si256(v_sel), _mm512_castsi512_si256(y_sel), k, vidx0);
                                            if (__builtin_expect(um != 0, 0)) {
                                                alignas(64) u32 idxs[16];
                                                _mm512_store_si512(idxs, vidx0);
                                                if (!m_6) {
                                                    i64 tev = base + (i64)lo_in;
                                                    while (um) { unsigned q = (unsigned)__builtin_ctz(um); um &= um - 1; tok[ntok++] = {tev, idxs[q], 0u}; }
                                                } else {
                                                    __m512i vlo = ch_prop32(_mm512_and_si512(v, z4095), m_6, lo_in, sh0, sh1, sh2, sh3, sh4);
                                                    __m512i lo_sel = _mm512_maskz_compress_epi16((__mmask32)mm, vlo);
                                                    alignas(64) u16 los[32]; _mm512_store_si512(los, lo_sel);
                                                    while (um) { unsigned q = (unsigned)__builtin_ctz(um); um &= um - 1; tok[ntok++] = {base + (i64)los[q], idxs[q], 0u}; }
                                                }
                                            }
                                        } else {
                                            while (mm) {
                                                unsigned l = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                                                u32 wd = w[i + l];
                                                u32 m6b = m_6 & ((1u << l) - 1u);
                                                u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                                push_scalar_if_unseen((int)(wd & 0x7FFu), (int)(w[i + l - 1] & 0xFFFu), (int)((wd >> 11) & 1u), base + (i64)lo_v, ntok, 0);
                                            }
                                        }
                                    }
                                    i += 32; continue;
                                }
                            }
                            __m512i vy = ch_prop32(v, m_row, y_in, sh0, sh1, sh2, sh3, sh4);
                            if constexpr (Y0 > 0 || Y1 < H)
                                m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vy, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vy, zY1);
                            u32 mm = (u32)m_ok;
                            if (mm) {
                                if (fseen) {
                                    __m512i v_sel = _mm512_maskz_compress_epi16((__mmask32)mm, v);
                                    __m512i y_sel = _mm512_maskz_compress_epi16((__mmask32)mm, vy);
                                    u32 k = (u32)__builtin_popcount(mm);
                                    u32 k0 = k <= 16 ? k : 16;
                                    __m512i vidx0, vidx1;
                                    u32 um0 = simd_sng_check16(_mm512_castsi512_si256(v_sel), _mm512_castsi512_si256(y_sel), k0, vidx0);
                                    u32 um1 = (k > 16) ? simd_sng_check16(_mm512_extracti64x4_epi64(v_sel, 1), _mm512_extracti64x4_epi64(y_sel, 1), k - 16, vidx1) : 0u;
                                    if (__builtin_expect((um0 | um1) != 0, 0)) {
                                        alignas(64) u32 idxs[32];
                                        _mm512_store_si512(idxs, vidx0);
                                        if (um1) _mm512_store_si512(idxs + 16, vidx1);
                                        u32 um_all = um0 | (um1 << 16);
                                        if (!m_6) {
                                            i64 tev = base + (i64)lo_in;
                                            while (um_all) { unsigned q = (unsigned)__builtin_ctz(um_all); um_all &= um_all - 1; tok[ntok++] = {tev, idxs[q], 0u}; }
                                        } else {
                                            __m512i vlo = ch_prop32(_mm512_and_si512(v, z4095), m_6, lo_in, sh0, sh1, sh2, sh3, sh4);
                                            __m512i lo_sel = _mm512_maskz_compress_epi16((__mmask32)mm, vlo);
                                            alignas(64) u16 los[32]; _mm512_store_si512(los, lo_sel);
                                            while (um_all) { unsigned q = (unsigned)__builtin_ctz(um_all); um_all &= um_all - 1; tok[ntok++] = {base + (i64)los[q], idxs[q], 0u}; }
                                        }
                                    }
                                } else {
                                    alignas(64) u16 ya[32]; _mm512_store_si512(ya, vy);
                                    while (mm) {
                                        unsigned l = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                                        u32 wd = w[i + l];
                                        u32 m6b = m_6 & ((1u << l) - 1u);
                                        u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                        push_scalar_if_unseen((int)(wd & 0x7FFu), (int)ya[l], (int)((wd >> 11) & 1u), base + (i64)lo_v, ntok, 0);
                                    }
                                }
                            }
                            i += 32; continue;
                        }

                        if (!m_row && (y_in < (u16)Y0 || y_in >= (u16)Y1)) {
                            u32 t32 = (i + 32 < n_total) ? (u32)(w[i + 32] >> 12) : 15u;
                            u32 t33 = (i + 33 < n_total) ? (u32)(w[i + 33] >> 12) : 15u;
                            u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                            u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                            u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                            if (m_vb) {
                                unsigned lb = 31u - (unsigned)__builtin_clz(m_vb);
                                hasvb = 1; vbc = w[i + lb] & 0xFFFu;
                                g = (lb < 31u) ? (int)__builtin_popcount(m_vec >> (lb + 1)) : 0;
                            } else g += (int)__builtin_popcount(m_vec);
                            i += 32; continue;
                        }

                        __m512i vy = m_row ? ch_prop32(v, m_row, y_in, sh0, sh1, sh2, sh3, sh4) : _mm512_set1_epi16((short)y_in);
                        if constexpr (Y0 > 0 || Y1 < H)
                            m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vy, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vy, zY1);

                        u32 rem_sng = (u32)m_ok;
                        if (fseen && rem_sng) {
                            __m512i v_sel = _mm512_maskz_compress_epi16((__mmask32)rem_sng, v);
                            __m512i y_sel = _mm512_maskz_compress_epi16((__mmask32)rem_sng, vy);
                            u32 k = (u32)__builtin_popcount(rem_sng);
                            u32 k0 = k <= 16 ? k : 16;
                            __m512i vidx0, vidx1;
                            u32 um0 = simd_sng_check16(_mm512_castsi512_si256(v_sel), _mm512_castsi512_si256(y_sel), k0, vidx0);
                            u32 um1 = (k > 16) ? simd_sng_check16(_mm512_extracti64x4_epi64(v_sel, 1), _mm512_extracti64x4_epi64(y_sel, 1), k - 16, vidx1) : 0u;
                            u32 um_all = um0 | (um1 << 16);
                            if (__builtin_expect(um_all == 0, 1)) {
                                rem_sng = 0;
                            } else {
                                __m512i l_sel = _mm512_maskz_compress_epi16((__mmask32)rem_sng, iota16);
                                alignas(64) u16 ls[32]; _mm512_store_si512(ls, l_sel);
                                u32 filt = 0;
                                while (um_all) { unsigned q = (unsigned)__builtin_ctz(um_all); um_all &= um_all - 1; filt |= 1u << ls[q]; }
                                rem_sng = filt;
                            }
                        }

                        u32 t32 = (i + 32 < n_total) ? (u32)(w[i + 32] >> 12) : 15u;
                        u32 t33 = (i + 33 < n_total) ? (u32)(w[i + 33] >> 12) : 15u;
                        u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                        u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                        u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                        if (!rem_sng && !m_vb) {
                            int p_b0 = (int)((vbc >> 11) & 1u);
                            int bx0 = (int)(vbc & 0x7FFu) + 32 * g;
                            if (!hasvb || !((POL_MASK >> p_b0) & 1) || bx0 >= X1) {
                                g += (int)__builtin_popcount(m_vec);
                                i += 32; continue;
                            }
                        }

                        alignas(64) u16 yarr[32];
                        if (m_row) _mm512_store_si512(yarr, vy);
                        u32 rem_vec = m_vec, rem_vb = m_vb;
                        u32 cur_bx = (vbc & 0x7FFu) + (u32)(32 * g);
                        while (rem_vec) {
                            unsigned lane = (unsigned)__builtin_ctz(rem_vec); rem_vec &= rem_vec - 1;
                            u32 before = (1u << lane) - 1u;
                            u32 run = rem_sng & before;
                            if (run) {
                                rem_sng &= ~run;
                                while (run) {
                                    unsigned l = (unsigned)__builtin_ctz(run); run &= run - 1;
                                    u32 wd = w[i + l];
                                    u32 m6b = m_6 & ((1u << l) - 1u);
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    int yl = m_row ? (int)yarr[l] : (int)y_in;
                                    push_scalar_if_unseen((int)(wd & 0x7FFu), yl, (int)((wd >> 11) & 1u), base + (i64)lo_v, ntok, 0);
                                }
                            }
                            u32 vb_b = rem_vb & before;
                            if (vb_b) {
                                unsigned lb = 31u - (unsigned)__builtin_clz(vb_b);
                                hasvb = 1; vbc = w[i + lb] & 0xFFFu; cur_bx = vbc & 0x7FFu; g = 0; rem_vb ^= vb_b;
                            }
                            int bx = (int)cur_bx; cur_bx += 32u; ++g;
                            int p_b = (int)((vbc >> 11) & 1u);
                            int y_l = m_row ? (int)yarr[lane] : (int)y_in;
                            if (__builtin_expect(hasvb && ((POL_MASK >> p_b) & 1) && y_l >= Y0 && y_l < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1, KEEP_ALL)) {
                                u32 m = ch_vec_mask_at(w, i + lane, n_total);
                                if (m) {
                                    u32 m6b = m_6 & before;
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    push_vec32_if_unseen(bx, y_l, p_b, m, base + (i64)lo_v, ntok, fseen);
                                }
                            }
                        }
                        while (rem_sng) {
                            unsigned l = (unsigned)__builtin_ctz(rem_sng); rem_sng &= rem_sng - 1;
                            u32 wd = w[i + l];
                            u32 m6b = m_6 & ((1u << l) - 1u);
                            u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                            int yl = m_row ? (int)yarr[l] : (int)y_in;
                            push_scalar_if_unseen((int)(wd & 0x7FFu), yl, (int)((wd >> 11) & 1u), base + (i64)lo_v, ntok, 0);
                        }
                        if (rem_vb) { unsigned lb = 31u - (unsigned)__builtin_clz(rem_vb); hasvb = 1; vbc = w[i + lb] & 0xFFFu; g = 0; }
                        i += 32; continue;
                    }
                }
                i64 lim = i + 32;
                while (i < lim) {
                    u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
                    if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); y_cur_w = orig_rv ? (u16)c : (u16)0xFFFFu; ++i; }
                    else if (ty == 2) {
                        if (orig_rv && (full_win || (tt >= T0 && tt < T1))) {
                            int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u);
                            if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1))
                                push_scalar_if_unseen(x, y, p, tt, ntok, fseen);
                        } ++i;
                    } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                    else if (ty == 4 && i + 2 < n_total && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                        if (orig_rv) {
                            int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                            int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                            if (hasvb && (full_win || (tt >= T0 && tt < T1)) && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) {
                                u32 m = ch_vec_mask_at(w, i, n_total);
                                if (m) push_vec32_if_unseen(bx, y, p, m, tt, ntok, fseen);
                            }
                        } i += 3;
                    } else if (ty == 6) { low = c; tt = base + low; ++i; }
                    else if (ty == 8) {
                        int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
                        base = (loops << 24) | ((i64)hv << 12); tt = base + low;
                        v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev));
                        if (!full_win && base >= T1 + 4096) { i = b; break; }
                        ++i;
                    } else ++i;
                }
            }
            while (i < b) {
                u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
                if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); y_cur_w = orig_rv ? (u16)c : (u16)0xFFFFu; ++i; }
                else if (ty == 2) {
                    if (orig_rv && (full_win || (tt >= T0 && tt < T1))) {
                        int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u);
                        if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1))
                            push_scalar_if_unseen(x, y, p, tt, ntok, fseen);
                    } ++i;
                } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                else if (ty == 4 && i + 2 < n_total && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                    if (orig_rv) {
                        int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                        int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                        if (hasvb && (full_win || (tt >= T0 && tt < T1)) && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) {
                            u32 m = ch_vec_mask_at(w, i, n_total);
                            if (m) push_vec32_if_unseen(bx, y, p, m, tt, ntok, fseen);
                        }
                    } i += 3;
                } else if (ty == 6) { low = c; tt = base + low; ++i; }
                else if (ty == 8) {
                    int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
                    base = (loops << 24) | ((i64)hv << 12); tt = base + low;
                    if (!full_win && base >= T1 + 4096) break;
                    ++i;
                } else ++i;
            }

            if (ntok == 0) continue;
            if (!fseen) {
                i64 cm = CH_IMIN;
                for (size_t k = 0; k < ntok; ++k) if (tok[k].t > cm) cm = tok[k].t;
                tref = cm;
                if (hor_guard_us > 0 && (tref - hor_guard_min_t) < hor_guard_us) return -2;
                clear_prev_out(st, out, reuse);
                cleared = 1;
            }
            if (commit_toks(ntok) != 0) {
                memset(seen, 0, seen_words * sizeof(u32));
                st->prev_ndirty = N_PTS;
                return -1;
            }
        }

        if (!cleared) {
            if (hor_guard_us > 0) return -2;
            clear_prev_out(st, out, reuse);
        } else {
            if constexpr (TRACK_DIRTY) {
                if (ndirty < (N_PTS >> 5)) {
                    for (size_t k = 0; k < ndirty; ++k) seen[dirty[k] >> 5] = 0;
                } else {
                    memset(seen, 0, seen_words * sizeof(u32));
                }
            } else {
                memset(seen, 0, seen_words * sizeof(u32));
            }
        }
        st->prev_ndirty = TRACK_DIRTY ? ndirty : N_PTS;
        st->prev_vox_used_ev = 0;
        if (tref_out) *tref_out = tref;
        return 1;
    }

    template <int TRACK_DIRTY = 1>
    static inline void run_range_tsurf_or_voxel(
        const u16 *w, i64 n_total, i64 a, i64 b, const ChainEnt &e,
        i64 T0, i64 T1, i64 win_t0_base, double tau_ms, double win_ms,
        const float *exp_lut, int lut_cap,
        ChWorkerState *st, float *out, int reuse, i64 known_tref)
    {
        const int full_win = (T0 == CH_IMIN && T1 == CH_IMAX);
        i64 win_span = full_win ? 60000000LL : (T1 - T0);
        const int use_s16 = (SINK == 0 && !full_win && win_span <= 60000);
        const int use_d16_full = (USE_D16 && full_win);
        const int use_d16_win = (USE_D16 && !full_win && win_span <= 55000);
        const int use_d16 = use_d16_full || use_d16_win;
        int direct_vox = (SINK == 1 && known_tref != CH_IMIN);
        const size_t N_TS_PTS = SINGLE_PLANE ? OUT_HW : (2 * OUT_HW);
        const size_t ts_blk_words = ((N_TS_PTS + 31) / 32 + 63) / 64;
        const size_t vox_bin_words = ((OUT_HW + 63) / 64 + 63) / 64;
        const int fused_s16_clear = (SINK == 0 && use_s16 && reuse && st->prev_blk_mode == 1 && st->prev_blk_words == ts_blk_words);
        if (!fused_s16_clear) clear_prev_out(st, out, reuse);
        u32 d_ep = 0, s_ep = 0;
        int need_d32 = (DENOISE != 0 && !use_d16);
        int need_s32 = (SINK == 0 && !use_s16);
        if (need_d32 || need_s32) bump_epochs(st, win_span, need_d32, need_s32, d_ep, s_ep);
        const u32 s_key0 = s_ep + 8192u;
        if (use_s16) {
            ch_worker_ensure_surf_u16(st, N_TS_PTS + 64);
            ch_worker_ensure_blk(st, ts_blk_words);
        } else if constexpr (SINK == 1 && TRACK_DIRTY) {
            if (direct_vox) ch_worker_ensure_blk(st, (size_t)BINS * vox_bin_words);
        }

        u16 *d16 = nullptr;
        u32 *d_dirty = nullptr;
        size_t nd_d = 0, d_lim = PAD_N / 4;
        int d_ovf = 0;
        i64 d_base = 0;
        const u16 dt16 = (u16)DENOISE_DT;
        if (use_d16) {
            ch_worker_ensure_denoise_u16(st, PAD_N + 64);
            d16 = st->denoise_u16;
            if (use_d16_win) {
                ch_worker_ensure_ddirty(st, d_lim + 64);
                d_dirty = st->d_dirty;
                d_base = win_t0_base - DENOISE_DT - 2;
            } else {
                d_base = win_t0_base - DENOISE_DT - 4098;
            }
        }
        auto maybe_rebase_d16 = [&](i64 t_now) {
            if constexpr (USE_D16) {
                if (__builtin_expect(use_d16_full && (t_now - d_base >= 60000), 0)) {
                    i64 nb = t_now - DENOISE_DT - 4098;
                    i64 sh = nb - d_base;
                    if (sh > 0) {
                        if (sh >= 65535) memset(d16, 0, (PAD_N + 32) * sizeof(u16));
                        else ch_rebase_u16(d16, PAD_N + 32, (u16)sh);
                        d_base = nb;
                    }
                }
            }
        };

        u32 *d_ts = st->denoise_ts;
        u32 *s_ts = st->surf_ts;
        u16 *s16 = st->surf_u16;
        u64 *blk = st->blk_dirty;
        u64 *prev_blk = st->prev_blk_dirty;
        u32 *dirty = st->dirty;
        size_t ndirty = 0;
        u32 dt32 = (u32)DENOISE_DT;

        size_t nev = 0;
        if constexpr (SINK == 1) {
            if (!direct_vox) ch_worker_ensure_ev(st, 65536);
        }
        u32 *ev_pix = st->ev_pix;
        u32 *ev_trel = st->ev_trel;
        size_t ev_cap = st->ev_cap;

        i64 loops = e.loops, base = e.base, low = e.low; int prev = e.hv, g = e.g;
        int orig_rv = e.has_y && ((e.y_word >> 12) == 0) && ((e.y_word & 0xFFFu) < (u32)H);
        u16 y_cur_w = orig_rv ? (u16)(e.y_word & 0xFFFu) : (u16)0xFFFFu;
        int hasvb = e.has_vb; u32 vbc = e.vb_word & 0xFFFu;
        i64 tt = base + low;
        i64 tref = CH_IMIN;
        i64 last_vox_t = CH_IMIN;
        int v_skip = 1;
        float *v_p0 = nullptr, *v_p1 = nullptr;
        u64 *v_blk0 = nullptr, *v_blk1 = nullptr;
        float v_f0_pos = 0.0f, v_f1_pos = 0.0f;

        u32 q_pix[256];
        i64 q_t[256];
        int q_n = 0;

        const VoxLut *vlut = (SINK == 1 && direct_vox) ? cached_vox_lut(win_ms) : nullptr;
        const float *vl_f0 = vlut ? vlut->f0.data() : nullptr;
        const float *vl_f1 = vlut ? vlut->f1.data() : nullptr;
        const u8 *vl_lo = vlut ? vlut->lo.data() : nullptr;
        const u8 *vl_fl = vlut ? vlut->flags.data() : nullptr;
        const int vl_cap = vlut ? vlut->cap : 0;

        auto update_vox_cache = [&](i64 t_val) {
            last_vox_t = t_val;
            if (vlut) {
                i64 dt = known_tref - t_val;
                if (__builtin_expect((u64)dt < (u64)vl_cap, 1)) {
                    u8 fl = vl_fl[(size_t)dt];
                    if (fl & 1) {
                        v_skip = 0;
                        int lo = (int)vl_lo[(size_t)dt];
                        v_f0_pos = vl_f0[(size_t)dt];
                        v_f1_pos = vl_f1[(size_t)dt];
                        int lo_ok = (fl & 2) != 0;
                        int hi_ok = (fl & 4) != 0;
                        v_p0 = lo_ok ? (out + (size_t)lo * OUT_HW) : nullptr;
                        v_p1 = hi_ok ? (out + (size_t)(lo + 1) * OUT_HW) : nullptr;
                        if constexpr (TRACK_DIRTY) {
                            v_blk0 = lo_ok ? (blk + (size_t)lo * vox_bin_words) : nullptr;
                            v_blk1 = hi_ok ? (blk + (size_t)(lo + 1) * vox_bin_words) : nullptr;
                        }
                    } else {
                        v_skip = 1;
                    }
                    return;
                }
            }
            double age = (double)(known_tref - t_val) * 0.001;
            v_skip = (age > win_ms || age < 0.0);
            if (!v_skip) {
                double pos = (BINS == 1) ? 0.0 : (1.0 - age / win_ms) * (double)(BINS - 1);
                int lo = (int)pos;
                double uw = pos - (double)lo;
                float u = (float)uw;
                v_f0_pos = SINGLE_PLANE ? (CONST_SGN * (1.0f - u)) : (1.0f - u);
                v_f1_pos = SINGLE_PLANE ? (CONST_SGN * u) : u;
                int lo_ok = (lo >= 0 && lo < BINS);
                int hi_ok = (uw != 0.0 && lo + 1 < BINS);
                v_p0 = lo_ok ? (out + (size_t)lo * OUT_HW) : nullptr;
                v_p1 = hi_ok ? (out + (size_t)(lo + 1) * OUT_HW) : nullptr;
                if constexpr (TRACK_DIRTY) {
                    v_blk0 = lo_ok ? (blk + (size_t)lo * vox_bin_words) : nullptr;
                    v_blk1 = hi_ok ? (blk + (size_t)(lo + 1) * vox_bin_words) : nullptr;
                }
            }
        };

        auto flush_q = [&]() {
            if constexpr (DENOISE == 3 && SINK == 1) {
                for (int qi = 0; qi < q_n; ++qi) {
                    i64 tev = q_t[qi];
                    if (tev != last_vox_t) update_vox_cache(tev);
                    if (!v_skip) {
                        if constexpr (SINGLE_PLANE) {
                            u32 pix = q_pix[qi];
                            if (v_p0) v_p0[pix] += v_f0_pos;
                            if (v_p1) v_p1[pix] += v_f1_pos;
                            if constexpr (TRACK_DIRTY) {
                                u32 bw = pix >> 12; u64 bm = 1ULL << ((pix >> 6) & 63);
                                if (v_blk0) v_blk0[bw] |= bm;
                                if (v_blk1) v_blk1[bw] |= bm;
                            }
                        } else {
                            u32 pp = q_pix[qi];
                            u32 pix = pp >> 1;
                            float sgn = (pp & 1u) ? 1.0f : -1.0f;
                            if (v_p0) v_p0[pix] += sgn * v_f0_pos;
                            if (v_p1) v_p1[pix] += sgn * v_f1_pos;
                            if constexpr (TRACK_DIRTY) {
                                u32 bw = pix >> 12; u64 bm = 1ULL << ((pix >> 6) & 63);
                                if (v_blk0) v_blk0[bw] |= bm;
                                if (v_blk1) v_blk1[bw] |= bm;
                            }
                        }
                    }
                }
                q_n = 0;
            }
        };

        auto emit_scalar = [&](int x_raw, int y_raw, int p_raw, i64 t_ev) {
            int xm = x_raw - X0, ym = y_raw - Y0, pm = p_raw;
            if constexpr (DENOISE == 3 && SINK == 1) {
                if (use_d16_full && direct_vox) {
                    size_t pq = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(xm + 1);
                    u16 dk = (u16)(t_ev - d_base);
                    u16 fl = (u16)(dk - dt16);
                    u16 mx = ch_max8_u16(d16 + pq - STRIDE, d16 + pq, d16 + pq + STRIDE);
                    d16[pq] = dk;
                    int keep = (mx >= fl);
                    int xo = POST_FLIP_X ? (OUT_W - 1 - xm) : xm;
                    int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                    int po = POST_INV_POL ? (pm ^ 1) : pm;
                    u32 pix = (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo);
                    q_pix[q_n] = SINGLE_PLANE ? pix : ((pix << 1) | (u32)po);
                    q_t[q_n] = t_ev;
                    q_n += keep;
                    if (__builtin_expect(q_n >= 240, 0)) flush_q();
                    return;
                }
                if (use_d16_win && !direct_vox) {
                    size_t pq = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(xm + 1);
                    u16 dk = (u16)(t_ev - d_base);
                    u16 fl = (u16)(dk - dt16);
                    u16 mx = ch_max8_u16(d16 + pq - STRIDE, d16 + pq, d16 + pq + STRIDE);
                    d16[pq] = dk;
                    if (__builtin_expect(nd_d < d_lim, 1)) d_dirty[nd_d++] = (u32)pq; else d_ovf = 1;
                    u32 keep = (u32)(mx >= fl);
                    int xo = POST_FLIP_X ? (OUT_W - 1 - xm) : xm;
                    int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                    int po = POST_INV_POL ? (pm ^ 1) : pm;
                    u32 pix = (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo);
                    if (__builtin_expect(nev + 2 >= ev_cap, 0)) {
                        ch_worker_ensure_ev(st, nev + 65536);
                        ev_pix = st->ev_pix; ev_trel = st->ev_trel; ev_cap = st->ev_cap;
                    }
                    ev_pix[nev] = SINGLE_PLANE ? pix : ((pix << 1) | (u32)po);
                    ev_trel[nev] = (u32)(t_ev - win_t0_base);
                    nev += keep;
                    i64 ntref = (t_ev > tref) ? t_ev : tref;
                    tref = keep ? ntref : tref;
                    return;
                }
            }
            if constexpr (DENOISE != 0) {
                size_t pq = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(xm + 1);
                if (use_d16) {
                    u16 dk = (u16)(t_ev - d_base);
                    if constexpr (DENOISE == 1) {
                        u16 pt = d16[pq];
                        if (dk < pt || (u16)(dk - pt) < dt16) return;
                        d16[pq] = dk;
                        if (use_d16_win) { if (__builtin_expect(nd_d < d_lim, 1)) d_dirty[nd_d++] = (u32)pq; else d_ovf = 1; }
                    } else if constexpr (DENOISE == 2) {
                        u16 pt = d16[pq];
                        d16[pq] = dk;
                        if (use_d16_win) { if (__builtin_expect(nd_d < d_lim, 1)) d_dirty[nd_d++] = (u32)pq; else d_ovf = 1; }
                        if (dk < pt || (u16)(dk - pt) < dt16) return;
                    } else if constexpr (DENOISE == 3) {
                        u16 fl = (u16)(dk - dt16);
                        u16 mx = ch_max8_u16(d16 + pq - STRIDE, d16 + pq, d16 + pq + STRIDE);
                        d16[pq] = dk;
                        if (use_d16_win) { if (__builtin_expect(nd_d < d_lim, 1)) d_dirty[nd_d++] = (u32)pq; else d_ovf = 1; }
                        if (mx < fl) return;
                    }
                } else {
                    u32 dk = d_ep + (u32)(t_ev - win_t0_base);
                    if constexpr (DENOISE == 1) {
                        u32 pt = d_ts[pq];
                        if (dk - pt < dt32) return;
                        d_ts[pq] = dk;
                    } else if constexpr (DENOISE == 2) {
                        u32 pt = d_ts[pq];
                        d_ts[pq] = dk;
                        if (dk - pt < dt32) return;
                    } else if constexpr (DENOISE == 3) {
                        u32 fl = dk - dt32;
                        u32 mx = ch_max8_u32(d_ts + pq - STRIDE, d_ts + pq, d_ts + pq + STRIDE);
                        d_ts[pq] = dk;
                        if (mx < fl) return;
                    }
                }
            }
            int xo = POST_FLIP_X ? (OUT_W - 1 - xm) : xm;
            int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
            int po = POST_INV_POL ? (pm ^ 1) : pm;
            if (t_ev > tref) tref = t_ev;
            if constexpr (SINK == 0) {
                u32 idx = SINGLE_PLANE ? (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo)
                                       : (u32)((po ? 0 : OUT_HW) + (size_t)yo * (size_t)OUT_W + (size_t)xo);
                if (use_s16) {
                    u16 sk = (u16)(1 + (u32)(t_ev - win_t0_base));
                    s16[idx] = sk;
                    blk[idx >> 11] |= 1ULL << ((idx >> 5) & 63);
                } else {
                    u32 sk = s_key0 + (u32)(t_ev - win_t0_base);
                    u32 cur = s_ts[idx];
                    if (cur < s_ep) { dirty[ndirty++] = idx; s_ts[idx] = sk; }
                    else if (sk > cur) s_ts[idx] = sk;
                }
            } else {
                u32 pix = (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo);
                if (direct_vox) {
                    if (t_ev != last_vox_t) update_vox_cache(t_ev);
                    if (!v_skip) {
                        if constexpr (SINGLE_PLANE) {
                            if (v_p0) v_p0[pix] += v_f0_pos;
                            if (v_p1) v_p1[pix] += v_f1_pos;
                        } else {
                            float sgn = po ? 1.0f : -1.0f;
                            if (v_p0) v_p0[pix] += sgn * v_f0_pos;
                            if (v_p1) v_p1[pix] += sgn * v_f1_pos;
                        }
                        if constexpr (TRACK_DIRTY) {
                            u32 bw = pix >> 12; u64 bm = 1ULL << ((pix >> 6) & 63);
                            if (v_blk0) v_blk0[bw] |= bm;
                            if (v_blk1) v_blk1[bw] |= bm;
                        }
                    }
                } else {
                    if (__builtin_expect(nev >= ev_cap, 0)) {
                        ch_worker_ensure_ev(st, nev + 65536);
                        ev_pix = st->ev_pix; ev_trel = st->ev_trel; ev_cap = st->ev_cap;
                    }
                    ev_pix[nev] = SINGLE_PLANE ? pix : ((pix << 1) | (u32)po);
                    ev_trel[nev] = (u32)(t_ev - win_t0_base);
                    ++nev;
                }
            }
        };

        auto emit_vec32 = [&](int bx_raw, int y_raw, int p_raw, u32 m, i64 t_ev) {
            if (!m) return;
            if constexpr (DENOISE == 3 && SINK == 1) { if (q_n) flush_q(); }
            if (bx_raw >= X0 && bx_raw + 32 <= X1) {
                int bxm = bx_raw - X0, ym = y_raw - Y0, pm = p_raw;
                u32 mk = m;
                if constexpr (DENOISE != 0) {
                    if (use_d16) {
                        u16 dk = (u16)(t_ev - d_base);
                        size_t row_off = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(bxm + 1);
                        u16 *row = d16 + row_off;
                        if constexpr (DENOISE == 1) mk = ch_refr_vec32_kept_u16(row, m, dk, dt16);
                        else if constexpr (DENOISE == 2) mk = ch_refr_vec32_all_u16(row, m, dk, dt16);
                        else if constexpr (DENOISE == 3) mk = ch_baf_vec32_block_u16(row, STRIDE, m, dk, (u16)(dk - dt16));
                        if (use_d16_win && !d_ovf) {
                            u32 wr = (DENOISE == 1) ? mk : m;
                            if (nd_d + 32 <= d_lim) {
                                while (wr) { unsigned bit = (unsigned)__builtin_ctz(wr); wr &= wr - 1; d_dirty[nd_d++] = (u32)(row_off + bit); }
                            } else d_ovf = 1;
                        }
                    } else {
                        u32 dk = d_ep + (u32)(t_ev - win_t0_base);
                        u32 *row = d_ts + (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(bxm + 1);
                        if constexpr (DENOISE == 1) mk = ch_refr_vec32_kept(row, m, dk, dt32);
                        else if constexpr (DENOISE == 2) mk = ch_refr_vec32_all(row, m, dk, dt32);
                        else if constexpr (DENOISE == 3) mk = ch_baf_vec32_block(row, STRIDE, m, dk, dk - dt32);
                    }
                }
                if (!mk) return;
                if (t_ev > tref) tref = t_ev;
                int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                int po = POST_INV_POL ? (pm ^ 1) : pm;
                int bxo = POST_FLIP_X ? (OUT_W - 32 - bxm) : bxm;
                if constexpr (SINK == 0) {
                    u32 bidx = SINGLE_PLANE ? (u32)((size_t)yo * (size_t)OUT_W + (size_t)bxo)
                                            : (u32)((po ? 0 : OUT_HW) + (size_t)yo * (size_t)OUT_W + (size_t)bxo);
                    if (use_s16) {
                        u16 sk = (u16)(1 + (u32)(t_ev - win_t0_base));
                        if (__builtin_expect(__builtin_popcount(mk) <= 6, 1)) {
                            u32 mm = mk;
                            if constexpr (POST_FLIP_X) {
                                u32 rend = bidx + 31u;
                                while (mm) { unsigned bit = (unsigned)__builtin_ctz(mm); mm &= mm - 1; s16[rend - bit] = sk; }
                            } else {
                                while (mm) { unsigned bit = (unsigned)__builtin_ctz(mm); mm &= mm - 1; s16[bidx + bit] = sk; }
                            }
                        } else {
                            u32 mo = POST_FLIP_X ? ch_bitrev32(mk) : mk;
                            _mm512_mask_storeu_epi16(s16 + bidx, (__mmask32)mo, _mm512_set1_epi16((short)sk));
                        }
                        u32 bl0 = bidx >> 5, bl1 = (bidx + 31) >> 5;
                        blk[bl0 >> 6] |= 1ULL << (bl0 & 63);
                        blk[bl1 >> 6] |= 1ULL << (bl1 & 63);
                    } else {
                        u32 mo = POST_FLIP_X ? ch_bitrev32(mk) : mk;
                        u32 sk = s_key0 + (u32)(t_ev - win_t0_base);
                        __m512i vsk = _mm512_set1_epi32((int)sk);
                        __m512i vep = _mm512_set1_epi32((int)s_ep);
                        if (mo & 0xFFFFu) {
                            __mmask16 m0 = (__mmask16)mo;
                            __m512i c0 = _mm512_loadu_si512(s_ts + bidx);
                            __mmask16 is_new = _mm512_cmplt_epu32_mask(c0, vep);
                            u32 fr = (u32)(m0 & is_new);
                            while (fr) { unsigned bit = (unsigned)__builtin_ctz(fr); fr &= fr - 1; dirty[ndirty++] = bidx + bit; }
                            _mm512_mask_storeu_epi32(s_ts + bidx, m0 & (is_new | _mm512_cmpgt_epu32_mask(vsk, c0)), vsk);
                        }
                        if (mo >> 16) {
                            __mmask16 m1 = (__mmask16)(mo >> 16);
                            __m512i c1 = _mm512_loadu_si512(s_ts + bidx + 16);
                            __mmask16 is_new = _mm512_cmplt_epu32_mask(c1, vep);
                            u32 fr = (u32)(m1 & is_new);
                            while (fr) { unsigned bit = (unsigned)__builtin_ctz(fr); fr &= fr - 1; dirty[ndirty++] = bidx + 16 + bit; }
                            _mm512_mask_storeu_epi32(s_ts + bidx + 16, m1 & (is_new | _mm512_cmpgt_epu32_mask(vsk, c1)), vsk);
                        }
                    }
                } else {
                    u32 mo = POST_FLIP_X ? ch_bitrev32(mk) : mk;
                    u32 bpix = (u32)((size_t)yo * (size_t)OUT_W + (size_t)bxo);
                    if (direct_vox) {
                        if (t_ev != last_vox_t) update_vox_cache(t_ev);
                        if (!v_skip) {
                            float *p0 = v_p0 ? (v_p0 + bpix) : nullptr;
                            float *p1 = v_p1 ? (v_p1 + bpix) : nullptr;
                            if constexpr (SINGLE_PLANE) {
                                ch_vox_add_vec32(p0, p1, mo, v_f0_pos, v_f1_pos);
                            } else {
                                float sgn = po ? 1.0f : -1.0f;
                                ch_vox_add_vec32(p0, p1, mo, sgn * v_f0_pos, sgn * v_f1_pos);
                            }
                            if constexpr (TRACK_DIRTY) {
                                u32 bl0 = bpix >> 6, bl1 = (bpix + 31) >> 6;
                                if (v_blk0) {
                                    v_blk0[bl0 >> 6] |= 1ULL << (bl0 & 63);
                                    v_blk0[bl1 >> 6] |= 1ULL << (bl1 & 63);
                                }
                                if (v_blk1) {
                                    v_blk1[bl0 >> 6] |= 1ULL << (bl0 & 63);
                                    v_blk1[bl1 >> 6] |= 1ULL << (bl1 & 63);
                                }
                            }
                        }
                    } else {
                        u32 pop = (u32)__builtin_popcount(mo);
                        if (__builtin_expect(nev + pop > ev_cap, 0)) {
                            ch_worker_ensure_ev(st, nev + pop + 65536);
                            ev_pix = st->ev_pix; ev_trel = st->ev_trel; ev_cap = st->ev_cap;
                        }
                        u32 trel = (u32)(t_ev - win_t0_base);
                        u32 mm = mo;
                        while (mm) {
                            unsigned bit = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                            u32 pix = bpix + bit;
                            ev_pix[nev] = SINGLE_PLANE ? pix : ((pix << 1) | (u32)po);
                            ev_trel[nev] = trel;
                            ++nev;
                        }
                    }
                }
            } else {
                u32 mc = m;
                if (bx_raw < X0) mc &= ~((1u << (X0 - bx_raw)) - 1u);
                if (bx_raw + 32 > X1) mc &= ((X1 - bx_raw >= 32) ? 0xFFFFFFFFu : ((1u << (X1 - bx_raw)) - 1u));
                while (mc) {
                    unsigned bit = (unsigned)__builtin_ctz(mc); mc &= mc - 1;
                    emit_scalar(bx_raw + (int)bit, y_raw, p_raw, t_ev);
                }
            }
        };

        const __m512i z2 = _mm512_set1_epi16(2), z3 = _mm512_set1_epi16(3);
        const __m512i z4 = _mm512_set1_epi16(4), z5 = _mm512_set1_epi16(5), z6 = _mm512_set1_epi16(6), z8 = _mm512_set1_epi16(8);
        const __m512i zH = _mm512_set1_epi16((short)H), z2047 = _mm512_set1_epi16(2047);
        const __m512i zX0 = _mm512_set1_epi16((short)X0), zX1 = _mm512_set1_epi16((short)X1);
        const __m512i zY0 = _mm512_set1_epi16((short)Y0), zY1 = _mm512_set1_epi16((short)Y1);
        const __m512i z0x800 = _mm512_set1_epi16(0x800);
        const __m512i sh0 = _mm512_load_si512(CH_LUTS.sh[0]), sh1 = _mm512_load_si512(CH_LUTS.sh[1]);
        const __m512i sh2 = _mm512_load_si512(CH_LUTS.sh[2]), sh3 = _mm512_load_si512(CH_LUTS.sh[3]);
        const __m512i sh4 = _mm512_load_si512(CH_LUTS.sh[4]);
        __m512i v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev));

        i64 i = a;
        while (i + 32 <= b) {
            if (__builtin_expect(orig_rv && (full_win || (base >= T0 && base + 4095 < T1)), 1)) {
                maybe_rebase_d16(base + 4095);
                __m512i v = _mm512_loadu_si512(w + i);
                __m512i ty = _mm512_srli_epi16(v, 12);
                __mmask32 m_8 = _mm512_cmpeq_epi16_mask(ty, z8);
                __mmask32 m_8_chg = _mm512_mask_cmpneq_epi16_mask(m_8, v, v_hi_w);
                u32 m_row = (u32)_mm512_cmplt_epi16_mask(ty, z2);
                u32 bad_orig = m_row & ~(u32)_mm512_cmplt_epi16_mask(v, zH);
                if (__builtin_expect(!m_8_chg && !bad_orig, 1)) {
                    u32 m_6 = (u32)_mm512_cmpeq_epi16_mask(ty, z6);
                    u32 m_4 = (u32)_mm512_cmpeq_epi16_mask(ty, z4);
                    u32 m_vb = (u32)_mm512_cmpeq_epi16_mask(ty, z3);
                    u16 y_in = y_cur_w;
                    u16 lo_in = (u16)low;
                    if (m_row) y_cur_w = (u16)(w[i + (31u - (unsigned)__builtin_clz(m_row))] & 0xFFFu);
                    if (m_6) { low = (i64)(w[i + (31u - (unsigned)__builtin_clz(m_6))] & 0xFFFu); tt = base + low; }

                    __mmask32 m_sng = _mm512_cmpeq_epi16_mask(ty, z2);
                    if constexpr (POL_MASK == 2) m_sng = _mm512_mask_test_epi16_mask(m_sng, v, z0x800);
                    else if constexpr (POL_MASK == 1) m_sng &= ~_mm512_mask_test_epi16_mask(m_sng, v, z0x800);
                    __m512i vx = _mm512_and_si512(v, z2047);
                    __mmask32 m_ok = _mm512_mask_cmpge_epu16_mask(m_sng, vx, zX0) & _mm512_mask_cmplt_epu16_mask(m_sng, vx, zX1);

                    if (!m_4) {
                        if (m_vb) { hasvb = 1; vbc = w[i + (31u - (unsigned)__builtin_clz(m_vb))] & 0xFFFu; g = 0; }
                        if (!m_ok) { i += 32; continue; }
                        if (!m_row) {
                            if (y_in < (u16)Y0 || y_in >= (u16)Y1) { i += 32; continue; }
                            u32 mm = (u32)m_ok;
                            while (mm) {
                                unsigned l = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                                u32 wd = w[i + l];
                                u32 m6b = m_6 & ((1u << l) - 1u);
                                u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                emit_scalar((int)(wd & 0x7FFu), (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v);
                            }
                            i += 32; continue;
                        }
                        if (__builtin_expect(i > a, 1)) {
                            __m512i vp1 = _mm512_loadu_si512(w + i - 1);
                            u32 mpy1 = (u32)_mm512_cmplt_epi16_mask(_mm512_srli_epi16(vp1, 12), z2);
                            if (__builtin_expect(((u32)m_ok & ~mpy1) == 0, 1)) {
                                if constexpr (Y0 > 0 || Y1 < H)
                                    m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vp1, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vp1, zY1);
                                u32 mm = (u32)m_ok;
                                while (mm) {
                                    unsigned l = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                                    u32 wd = w[i + l];
                                    u32 m6b = m_6 & ((1u << l) - 1u);
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    emit_scalar((int)(wd & 0x7FFu), (int)(w[i + l - 1] & 0xFFFu), (int)((wd >> 11) & 1u), base + (i64)lo_v);
                                }
                                i += 32; continue;
                            }
                        }
                        __m512i vy = ch_prop32(v, m_row, y_in, sh0, sh1, sh2, sh3, sh4);
                        if constexpr (Y0 > 0 || Y1 < H)
                            m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vy, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vy, zY1);
                        if (m_ok) {
                            alignas(64) u16 ya[32]; _mm512_store_si512(ya, vy);
                            u32 mm = (u32)m_ok;
                            while (mm) {
                                unsigned l = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                                u32 wd = w[i + l];
                                u32 m6b = m_6 & ((1u << l) - 1u);
                                u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                emit_scalar((int)(wd & 0x7FFu), (int)ya[l], (int)((wd >> 11) & 1u), base + (i64)lo_v);
                            }
                        }
                        i += 32; continue;
                    }

                    if (!m_row && (y_in < (u16)Y0 || y_in >= (u16)Y1)) {
                        u32 t32 = (i + 32 < n_total) ? (u32)(w[i + 32] >> 12) : 15u;
                        u32 t33 = (i + 33 < n_total) ? (u32)(w[i + 33] >> 12) : 15u;
                        u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                        u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                        u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                        if (m_vb) {
                            unsigned lb = 31u - (unsigned)__builtin_clz(m_vb);
                            hasvb = 1; vbc = w[i + lb] & 0xFFFu;
                            g = (lb < 31u) ? (int)__builtin_popcount(m_vec >> (lb + 1)) : 0;
                        } else g += (int)__builtin_popcount(m_vec);
                        i += 32; continue;
                    }

                    __m512i vy = m_row ? ch_prop32(v, m_row, y_in, sh0, sh1, sh2, sh3, sh4) : _mm512_set1_epi16((short)y_in);
                    if constexpr (Y0 > 0 || Y1 < H)
                        m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vy, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vy, zY1);
                    u32 t32 = (i + 32 < n_total) ? (u32)(w[i + 32] >> 12) : 15u;
                    u32 t33 = (i + 33 < n_total) ? (u32)(w[i + 33] >> 12) : 15u;
                    u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                    u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                    u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                    u32 rem_sng = (u32)m_ok, rem_vec = m_vec, rem_vb = m_vb;
                    if (!rem_sng && !rem_vb) {
                        int p_b0 = (int)((vbc >> 11) & 1u);
                        int bx0 = (int)(vbc & 0x7FFu) + 32 * g;
                        if (!hasvb || !((POL_MASK >> p_b0) & 1) || bx0 >= X1) {
                            g += (int)__builtin_popcount(rem_vec);
                            i += 32; continue;
                        }
                    }
                    alignas(64) u16 yarr[32];
                    if (m_row) _mm512_store_si512(yarr, vy);
                    u32 cur_bx = (vbc & 0x7FFu) + (u32)(32 * g);
                    while (rem_vec) {
                        unsigned lane = (unsigned)__builtin_ctz(rem_vec); rem_vec &= rem_vec - 1;
                        u32 before = (1u << lane) - 1u;
                        u32 run = rem_sng & before;
                        if (run) {
                            rem_sng &= ~run;
                            while (run) {
                                unsigned l = (unsigned)__builtin_ctz(run); run &= run - 1;
                                u32 wd = w[i + l];
                                u32 m6b = m_6 & ((1u << l) - 1u);
                                u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                int yl = m_row ? (int)yarr[l] : (int)y_in;
                                emit_scalar((int)(wd & 0x7FFu), yl, (int)((wd >> 11) & 1u), base + (i64)lo_v);
                            }
                        }
                        u32 vb_b = rem_vb & before;
                        if (vb_b) {
                            unsigned lb = 31u - (unsigned)__builtin_clz(vb_b);
                            hasvb = 1; vbc = w[i + lb] & 0xFFFu; cur_bx = vbc & 0x7FFu; g = 0; rem_vb ^= vb_b;
                        }
                        int bx = (int)cur_bx; cur_bx += 32u; ++g;
                        int p_b = (int)((vbc >> 11) & 1u);
                        int y_l = m_row ? (int)yarr[lane] : (int)y_in;
                        if (__builtin_expect(hasvb && ((POL_MASK >> p_b) & 1) && y_l >= Y0 && y_l < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1, KEEP_ALL)) {
                            u32 m = ch_vec_mask_at(w, i + lane, n_total);
                            if (m) {
                                u32 m6b = m_6 & before;
                                u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                emit_vec32(bx, y_l, p_b, m, base + (i64)lo_v);
                            }
                        }
                    }
                    while (rem_sng) {
                        unsigned l = (unsigned)__builtin_ctz(rem_sng); rem_sng &= rem_sng - 1;
                        u32 wd = w[i + l];
                        u32 m6b = m_6 & ((1u << l) - 1u);
                        u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                        int yl = m_row ? (int)yarr[l] : (int)y_in;
                        emit_scalar((int)(wd & 0x7FFu), yl, (int)((wd >> 11) & 1u), base + (i64)lo_v);
                    }
                    if (rem_vb) { unsigned lb = 31u - (unsigned)__builtin_clz(rem_vb); hasvb = 1; vbc = w[i + lb] & 0xFFFu; g = 0; }
                    i += 32; continue;
                }
            }
            i64 lim = i + 32;
            while (i < lim) {
                u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
                if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); y_cur_w = orig_rv ? (u16)c : (u16)0xFFFFu; ++i; }
                else if (ty == 2) {
                    if (orig_rv && (full_win || (tt >= T0 && tt < T1))) {
                        int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u);
                        if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) {
                            maybe_rebase_d16(tt);
                            emit_scalar(x, y, p, tt);
                        }
                    } ++i;
                } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                else if (ty == 4 && i + 2 < n_total && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                    if (orig_rv) {
                        int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                        int p = (int)((vbc >> 11) & 1u);
                        int y = (int)y_cur_w;
                        if (hasvb && (full_win || (tt >= T0 && tt < T1)) && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) {
                            u32 m = ch_vec_mask_at(w, i, n_total);
                            if (m) { maybe_rebase_d16(tt); emit_vec32(bx, y, p, m, tt); }
                        }
                    } i += 3;
                } else if (ty == 6) { low = c; tt = base + low; ++i; }
                else if (ty == 8) {
                    int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
                    base = (loops << 24) | ((i64)hv << 12); tt = base + low;
                    v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev));
                    if (!full_win && base >= T1 + 4096) { i = b; break; }
                    ++i;
                } else ++i;
            }
        }
        while (i < b) {
            u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
            if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); y_cur_w = orig_rv ? (u16)c : (u16)0xFFFFu; ++i; }
            else if (ty == 2) {
                if (orig_rv && (full_win || (tt >= T0 && tt < T1))) {
                    int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u);
                    if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) {
                        maybe_rebase_d16(tt);
                        emit_scalar(x, y, p, tt);
                    }
                } ++i;
            } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
            else if (ty == 4 && i + 2 < n_total && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                if (orig_rv) {
                    int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                    int p = (int)((vbc >> 11) & 1u);
                    int y = (int)y_cur_w;
                    if (hasvb && (full_win || (tt >= T0 && tt < T1)) && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) {
                        u32 m = ch_vec_mask_at(w, i, n_total);
                        if (m) { maybe_rebase_d16(tt); emit_vec32(bx, y, p, m, tt); }
                    }
                } i += 3;
            } else if (ty == 6) { low = c; tt = base + low; ++i; }
            else if (ty == 8) {
                int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
                base = (loops << 24) | ((i64)hv << 12); tt = base + low;
                if (!full_win && base >= T1 + 4096) break;
                ++i;
            } else ++i;
        }

        if constexpr (DENOISE == 3 && SINK == 1) { if (q_n) flush_q(); }
        if (use_d16) {
            if (use_d16_full || d_ovf) memset(d16, 0, (PAD_N + 32) * sizeof(u16));
            else for (size_t k = 0; k < nd_d; ++k) d16[d_dirty[k]] = 0;
        }

        if constexpr (SINK == 0) {
            float *op = SINGLE_PLANE ? (out + ACTIVE_PLANE_OFF) : out;
            if (use_s16) {
                const __m512i vzi = _mm512_setzero_si512();
                const __m512 vzf = _mm512_setzero_ps();
                if (tref != CH_IMIN) {
                    u32 tref_k = 1u + (u32)(tref - win_t0_base);
                    double inv = 0.001 / tau_ms;
                    alignas(64) u16 vals[32];
                    for (size_t wi = 0; wi < ts_blk_words; ++wi) {
                        u64 bm = blk[wi];
                        u64 pm = fused_s16_clear ? prev_blk[wi] : 0ULL;
                        if (!(bm | pm)) continue;
                        blk[wi] = 0;
                        if (reuse) prev_blk[wi] = bm;
                        u64 only_prev = pm & ~bm;
                        while (only_prev) {
                            unsigned bit = (unsigned)__builtin_ctzll(only_prev); only_prev &= only_prev - 1;
                            size_t bq = (wi * 64 + bit) * 32;
                            if (__builtin_expect(bq + 32 <= N_TS_PTS, 1)) {
                                _mm512_storeu_ps(op + bq, vzf);
                                _mm512_storeu_ps(op + bq + 16, vzf);
                            } else if (bq < N_TS_PTS) {
                                memset(op + bq, 0, (N_TS_PTS - bq) * sizeof(float));
                            }
                        }
                        while (bm) {
                            unsigned bit = (unsigned)__builtin_ctzll(bm); bm &= bm - 1;
                            size_t bq = (wi * 64 + bit) * 32;
                            if (pm & (1ULL << bit)) {
                                if (__builtin_expect(bq + 32 <= N_TS_PTS, 1)) {
                                    _mm512_storeu_ps(op + bq, vzf);
                                    _mm512_storeu_ps(op + bq + 16, vzf);
                                } else if (bq < N_TS_PTS) {
                                    memset(op + bq, 0, (N_TS_PTS - bq) * sizeof(float));
                                }
                            }
                            if (__builtin_expect(bq + 32 <= N_TS_PTS, 1)) {
                                __m512i v = _mm512_loadu_si512(s16 + bq);
                                _mm512_storeu_si512(s16 + bq, vzi);
                                u32 m = (u32)_mm512_cmpneq_epi16_mask(v, vzi);
                                if (m) {
                                    _mm512_store_si512(vals, v);
                                    do {
                                        unsigned k = (unsigned)__builtin_ctz(m); m &= m - 1;
                                        u32 age = tref_k - (u32)vals[k];
                                        op[bq + k] = (age < (u32)lut_cap) ? exp_lut[age] : (float)std::exp(-((double)age * inv));
                                    } while (m);
                                }
                            } else {
                                for (size_t q = bq; q < N_TS_PTS; ++q) {
                                    u16 vv = s16[q];
                                    if (vv) {
                                        s16[q] = 0;
                                        u32 age = tref_k - (u32)vv;
                                        op[q] = (age < (u32)lut_cap) ? exp_lut[age] : (float)std::exp(-((double)age * inv));
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (size_t wi = 0; wi < ts_blk_words; ++wi) {
                        u64 pm = fused_s16_clear ? prev_blk[wi] : 0ULL;
                        blk[wi] = 0;
                        if (reuse) prev_blk[wi] = 0;
                        while (pm) {
                            unsigned bit = (unsigned)__builtin_ctzll(pm); pm &= pm - 1;
                            size_t bq = (wi * 64 + bit) * 32;
                            if (__builtin_expect(bq + 32 <= N_TS_PTS, 1)) {
                                _mm512_storeu_ps(op + bq, vzf);
                                _mm512_storeu_ps(op + bq + 16, vzf);
                            } else if (bq < N_TS_PTS) {
                                memset(op + bq, 0, (N_TS_PTS - bq) * sizeof(float));
                            }
                        }
                    }
                }
                st->prev_blk_mode = reuse ? 1 : 0;
                st->prev_blk_words = reuse ? ts_blk_words : 0;
                st->prev_ndirty = 0;
                st->prev_vox_used_ev = 0;
            } else {
                if (tref != CH_IMIN) {
                    u32 tref_k = s_key0 + (u32)(tref - win_t0_base);
                    double inv = 0.001 / tau_ms;
                    u32 age_zero = (u32)std::min<double>(4.0e9, 105.0 * tau_ms * 1000.0);
                    for (size_t k = 0; k < ndirty; ++k) {
                        u32 idx = dirty[k];
                        u32 age = tref_k - s_ts[idx];
                        op[idx] = (age < (u32)lut_cap) ? exp_lut[age]
                                : (age >= age_zero ? 0.0f : (float)std::exp(-((double)age * inv)));
                    }
                }
                st->prev_ndirty = ndirty;
                st->prev_blk_mode = 0;
                st->prev_blk_words = 0;
            }
        } else if (!direct_vox) {
            size_t b0[16], b1[16];
            for (int b = 0; b < BINS; ++b) { b0[b] = SIZE_MAX; b1[b] = 0; }
            if (tref != CH_IMIN && nev > 0) {
                u32 tref_r = (u32)(tref - win_t0_base);
                u32 last_r = ~0u;
                int lo = 0, skip = 1, lo_ok = 0, hi_ok = 0;
                float *p0 = nullptr, *p1 = nullptr;
                float f0p = 0.0f, f1p = 0.0f;
                for (size_t k = 0; k < nev; ++k) {
                    u32 tr = ev_trel[k];
                    if (tr != last_r) {
                        if (!skip) {
                            if (lo_ok && k > b1[lo]) b1[lo] = k;
                            if (hi_ok && k > b1[lo + 1]) b1[lo + 1] = k;
                        }
                        last_r = tr;
                        double age = (double)(tref_r - tr) * 0.001;
                        skip = (age > win_ms || age < 0.0);
                        if (!skip) {
                            double pos = (BINS == 1) ? 0.0 : (1.0 - age / win_ms) * (double)(BINS - 1);
                            lo = (int)pos;
                            double uw = pos - (double)lo;
                            float u = (float)uw;
                            f0p = SINGLE_PLANE ? (CONST_SGN * (1.0f - u)) : (1.0f - u);
                            f1p = SINGLE_PLANE ? (CONST_SGN * u) : u;
                            lo_ok = (lo >= 0 && lo < BINS);
                            hi_ok = (uw != 0.0 && lo + 1 < BINS);
                            p0 = lo_ok ? (out + (size_t)lo * OUT_HW) : nullptr;
                            p1 = hi_ok ? (out + (size_t)(lo + 1) * OUT_HW) : nullptr;
                            if (lo_ok && k < b0[lo]) b0[lo] = k;
                            if (hi_ok && k < b0[lo + 1]) b0[lo + 1] = k;
                        } else { p0 = nullptr; p1 = nullptr; lo_ok = 0; hi_ok = 0; }
                    }
                    if (skip) continue;
                    if constexpr (SINGLE_PLANE) {
                        u32 c = ev_pix[k];
                        if (p0) p0[c] += f0p;
                        if (p1) p1[c] += f1p;
                    } else {
                        u32 pp = ev_pix[k];
                        u32 c = pp >> 1;
                        float sgn = (pp & 1u) ? 1.0f : -1.0f;
                        if (p0) p0[c] += sgn * f0p;
                        if (p1) p1[c] += sgn * f1p;
                    }
                }
                if (!skip) {
                    if (lo_ok && nev > b1[lo]) b1[lo] = nev;
                    if (hi_ok && nev > b1[lo + 1]) b1[lo + 1] = nev;
                }
            }
            if constexpr (TRACK_DIRTY) {
                for (int b = 0; b < BINS; ++b) { st->prev_b0[b] = b0[b]; st->prev_b1[b] = b1[b]; }
                st->prev_vox_used_ev = 1;
                st->prev_vox_single = SINGLE_PLANE;
                st->prev_ndirty = 0;
            }
        } else {
            if constexpr (TRACK_DIRTY) {
                size_t tot_w = (size_t)BINS * vox_bin_words;
                if (reuse) {
                    memcpy(prev_blk, blk, tot_w * sizeof(u64));
                    memset(blk, 0, tot_w * sizeof(u64));
                    st->prev_blk_mode = 2;
                    st->prev_blk_words = vox_bin_words;
                } else {
                    memset(blk, 0, tot_w * sizeof(u64));
                    st->prev_blk_mode = 0;
                    st->prev_blk_words = 0;
                }
            } else {
                st->prev_blk_mode = 0;
                st->prev_blk_words = 0;
            }
            st->prev_vox_used_ev = 0;
            st->prev_ndirty = 0;
        }
    }
};
