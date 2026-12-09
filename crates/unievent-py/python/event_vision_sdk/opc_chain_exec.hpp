#pragma once
#include "opc_chain_kernels.hpp"

template <class Spec>
struct FusedPipelineEngine {
    using R = FusedWinRunner<Spec>;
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
    static constexpr int OUT_C = (SINK == 0) ? 2 : BINS;
    static constexpr size_t OUT_ELEMS = (size_t)OUT_C * OUT_HW;
    static constexpr int USE_D16 = R::USE_D16;
    static constexpr int SINGLE_PLANE = R::SINGLE_PLANE;
    static constexpr int KEEP_ALL = R::KEEP_ALL;
    static constexpr size_t ACTIVE_PLANE_OFF = R::ACTIVE_PLANE_OFF;
    static constexpr float CONST_SGN = R::CONST_SGN;
    static constexpr int LAYOUT_TAG = R::LAYOUT_TAG;
    static constexpr int S16_FITS_L2 = (SINK == 0 && (SINGLE_PLANE ? OUT_HW : (2 * OUT_HW)) * 2 <= 900000) ? 1 : 0;

    static i64 find_last_surviving_ts_tail(const u16 *w, i64 n, i64 f0, i64 tail_horizon_us, i64 *t_last_out) {
        i64 tstart_w = ch_tail_seek(w, n, tail_horizon_us);
        if (tstart_w < f0) tstart_w = f0;
        int hv0 = (tstart_w < n) ? (int)(w[tstart_w] & 0xFFFu) : 0;
        int prev = (tstart_w == f0) ? ((hv0 > 0) ? (hv0 - 1) : 1) : hv0;
        i64 loops = 0, base = ((i64)hv0 << 12), low = 0;
        int orig_rv = 0, hasvb = 0, g = 0; u32 yv = 0, vbc = 0;
        i64 raw_max = CH_IMIN, filt_max = CH_IMIN;
        u32 *bg = nullptr;
        u32 bg_ep = 0;
        i64 bg_t0 = CH_IMIN;
        if constexpr (DENOISE == 3) {
            ChWorkerState *ws = ch_worker_state_get(0);
            u32 dummy = 0;
            R::bump_epochs(ws, tail_horizon_us + 200000, 1, 0, bg_ep, dummy);
            bg = ws->denoise_ts;
        }

        for (i64 i = tstart_w; i < n; ) {
            u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
            if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); yv = c; ++i; }
            else if (ty == 2) {
                if (orig_rv && (c & 0x7FFu) < (u32)W) {
                    i64 tt = base + low;
                    if (tt > raw_max) raw_max = tt;
                    int x = (int)(c & 0x7FFu), y = (int)yv, p = (int)((c >> 11) & 1u);
                    if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) {
                        if constexpr (DENOISE == 0) {
                            if (tt > filt_max) filt_max = tt;
                        } else if constexpr (DENOISE == 3) {
                            if (bg_t0 == CH_IMIN) bg_t0 = tt;
                            u32 dk = bg_ep + (u32)(tt - bg_t0);
                            size_t pq = (size_t)(y - Y0 + 1) * (size_t)STRIDE + (size_t)(x - X0 + 1);
                            u32 mx = ch_max8_u32(bg + pq - STRIDE, bg + pq, bg + pq + STRIDE);
                            bg[pq] = dk;
                            if (mx >= dk - (u32)DENOISE_DT && tt > filt_max) filt_max = tt;
                        }
                    }
                } ++i;
            } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
            else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                if (orig_rv) {
                    int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                    if (hasvb && bx + 32 <= W) {
                        u32 m = ch_vec_mask_at(w, i, n);
                        if (m) {
                            i64 tt = base + low;
                            if (tt > raw_max) raw_max = tt;
                            int p = (int)((vbc >> 11) & 1u);
                            int y = (int)yv;
                            if (((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 > X0 && bx < X1) {
                                u32 mc = m;
                                if (bx < X0) mc &= ~((1u << (X0 - bx)) - 1u);
                                if (bx + 32 > X1) mc &= ((X1 - bx >= 32) ? 0xFFFFFFFFu : ((1u << (X1 - bx)) - 1u));
                                if constexpr (DENOISE == 0) {
                                    if (mc && tt > filt_max) filt_max = tt;
                                } else if constexpr (DENOISE == 3) {
                                    if (bg_t0 == CH_IMIN) bg_t0 = tt;
                                    u32 dk = bg_ep + (u32)(tt - bg_t0);
                                    int ym = y - Y0;
                                    while (mc) {
                                        unsigned bit = (unsigned)__builtin_ctz(mc); mc &= mc - 1;
                                        int xm = bx + (int)bit - X0;
                                        size_t pq = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(xm + 1);
                                        u32 mx = ch_max8_u32(bg + pq - STRIDE, bg + pq, bg + pq + STRIDE);
                                        bg[pq] = dk;
                                        if (mx >= dk - (u32)DENOISE_DT && tt > filt_max) filt_max = tt;
                                    }
                                }
                            }
                        }
                    }
                } i += 3;
            } else if (ty == 6) { low = c; ++i; }
            else if (ty == 8) {
                int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
                base = (loops << 24) | ((i64)hv << 12); ++i;
            } else ++i;
        }
        if (filt_max != CH_IMIN && raw_max != CH_IMIN) {
            *t_last_out = raw_max - filt_max;
            return 1;
        }
        return 0;
    }

    static i64 find_last_surviving_fast(const u16 *w, i64 n, i64 f0, i64 *t_last_out) {
        if (find_last_surviving_ts_tail(w, n, f0, 10000, t_last_out)) return 1;
        return find_last_surviving_ts_tail(w, n, f0, 120000, t_last_out);
    }

    static void band_finalize_ev(ChWorkerState *ws, size_t nev, u32 tref_r, double win_ms, float *out) {
        const int nbands = (OUT_H + CH_BAND_ROWS - 1) / CH_BAND_ROWS;
        const size_t bpix = (size_t)CH_BAND_ROWS * (size_t)OUT_W;
        ChThreadFifo *fifo = ch_fifo_get(0, nbands, nev);
        ch_fifo_reset(fifo, nbands);
        u32 band_last_tr[CH_MAX_BANDS];
        for (int b = 0; b < nbands; ++b) band_last_tr[b] = ~0u;
        const u32 *ev_pix = ws->ev_pix;
        const u32 *ev_trel = ws->ev_trel;
        const u32 win_us = (u32)std::ceil(win_ms * 1000.0) + 4u;
        for (size_t k = 0; k < nev; ++k) {
            u32 tr = ev_trel[k];
            u32 age = tref_r - tr;
            if (age > win_us) continue;
            u32 pp = ev_pix[k];
            u32 pix = SINGLE_PLANE ? pp : (pp >> 1);
            u32 po = SINGLE_PLANE ? 0u : (pp & 1u);
            unsigned band = (unsigned)(pix / (u32)bpix);
            u32 loc = pix - band * (u32)bpix;
            u32 key = (loc << 1) | po;
            if (age == band_last_tr[band]) {
                u32 *dst = ch_fifo_space(fifo, band, 1);
                *dst++ = key | CH_TOK_SAME_AGE;
                fifo->tail[band] = dst;
            } else {
                band_last_tr[band] = age;
                u32 *dst = ch_fifo_space(fifo, band, 2);
                *dst++ = key;
                *dst++ = age;
                fifo->tail[band] = dst;
            }
        }
        ch_worker_ensure_band(ws, (size_t)BINS * bpix);
        float *st = ws->band_buf;
        for (int band = 0; band < nbands; ++band) {
            uintptr_t tail = (uintptr_t)fifo->tail[band];
            uintptr_t first_base = (uintptr_t)fifo->pages[band].words;
            int row0 = band * CH_BAND_ROWS;
            int nrows = CH_BAND_ROWS;
            if (row0 + nrows > OUT_H) nrows = OUT_H - row0;
            size_t ncopy = (size_t)nrows * (size_t)OUT_W;
            size_t base_q = (size_t)row0 * (size_t)OUT_W;
            if (tail == first_base && fifo->pages[band].next == 0) {
                for (int bi = 0; bi < BINS; ++bi) memset(out + (size_t)bi * OUT_HW + base_q, 0, ncopy * sizeof(float));
                continue;
            }
            memset(st, 0, (size_t)BINS * bpix * sizeof(float));
            u32 last_age = ~0u;
            int lo = 0, skip = 1, hi_ok = 0;
            float f0p = 0.0f, f1p = 0.0f;
            float *p0 = nullptr, *p1 = nullptr;
            uintptr_t last_pg = (tail - 1) & ~(uintptr_t)(CH_FIFO_PAGE_BYTES - 1);
            const ChFifoPage *pg = &fifo->pages[band];
            for (;;) {
                int is_last = ((uintptr_t)pg == last_pg);
                unsigned used = is_last ? (unsigned)((tail - last_pg - 8) / sizeof(u32)) : pg->used;
                const u32 *p = pg->words, *end = p + used;
                while (p < end) {
                    u32 h = *p++;
                    if (!(h & CH_TOK_SAME_AGE)) {
                        u32 age = *p++;
                        if (age != last_age) {
                            last_age = age;
                            double am = (double)age * 0.001;
                            skip = (am > win_ms || am < 0.0);
                            if (!skip) {
                                double pos = (BINS == 1) ? 0.0 : (1.0 - am / win_ms) * (double)(BINS - 1);
                                lo = (int)pos;
                                double uw = pos - (double)lo;
                                float u = (float)uw;
                                f0p = SINGLE_PLANE ? (CONST_SGN * (1.0f - u)) : (1.0f - u);
                                f1p = SINGLE_PLANE ? (CONST_SGN * u) : u;
                                hi_ok = (uw != 0.0 && lo + 1 < BINS);
                                p0 = (lo >= 0 && lo < BINS) ? (st + (size_t)lo * bpix) : nullptr;
                                p1 = hi_ok ? (st + (size_t)(lo + 1) * bpix) : nullptr;
                            } else { p0 = nullptr; p1 = nullptr; }
                        }
                    }
                    if (skip) continue;
                    unsigned q = (h & 0x3FFFFFFFu) >> 1;
                    if constexpr (SINGLE_PLANE) {
                        if (p0) p0[q] += f0p;
                        if (p1) p1[q] += f1p;
                    } else {
                        float sgn = (h & 1u) ? 1.0f : -1.0f;
                        if (p0) p0[q] += sgn * f0p;
                        if (p1) p1[q] += sgn * f1p;
                    }
                }
                if (is_last) break;
                pg = &fifo->pages[pg->next];
            }
            for (int bi = 0; bi < BINS; ++bi)
                memcpy(out + (size_t)bi * OUT_HW + base_q, st + (size_t)bi * bpix, ncopy * sizeof(float));
        }
    }

    struct WinStream1T {
        RawBufC rb;
        ChainIndexC idx;
        int use_vox_idx;
        int use_rev_idx;
        i64 n_slices;
        i64 pos;
        i64 wend, widx, t_first, dt_us;
        i64 loops, base, low;
        int prev, g, orig_rv, hasvb;
        u16 y_cur_w;
        u32 vbc;
        int done;
        int reuse;
        double tau_ms, win_ms;
        const float *exp_lut;
        u32 lut_cap;
        ChWorkerState *ws;
        float *fresh_out;
    };

    static WinStream1T *stream1t_open(const char *path, i64 dt_us, double tau_ms, double win_ms, int reuse) {
        auto *s = new WinStream1T();
        memset(&s->rb, 0, sizeof(s->rb));
        memset(&s->idx, 0, sizeof(s->idx));
        if (ch_raw_map(path, 1, &s->rb) != 0) { delete s; return nullptr; }
        s->dt_us = dt_us;
        s->tau_ms = tau_ms;
        s->win_ms = win_ms;
        s->reuse = reuse;
        s->widx = 0;
        s->use_vox_idx = 0;
        s->use_rev_idx = 0;
        s->n_slices = 0;
        if constexpr (SINK == 0) {
            const auto &lut = R::cached_tsurf_lut(tau_ms, (int)(dt_us + 2));
            s->exp_lut = lut.data();
            s->lut_cap = (u32)lut.size();
        } else {
            s->exp_lut = nullptr;
            s->lut_cap = 0;
        }
        s->ws = ch_worker_state_get(0);
        if (reuse) {
            ch_worker_ensure_out(s->ws, OUT_ELEMS, LAYOUT_TAG);
            s->fresh_out = nullptr;
        } else {
            s->fresh_out = nullptr;
        }

        if constexpr (SINK == 0 && DENOISE == 0 && !S16_FITS_L2) {
            i64 f0_est = ch_find_first_high(s->rb.w, s->rb.n);
            i64 t0_est = (f0_est < s->rb.n) ? ch_find_first_ts(s->rb.w, s->rb.n, f0_est, H, W) : CH_IMAX;
            i64 t1_est = (t0_est != CH_IMAX) ? ch_find_last_ts_fast(s->rb.w, s->rb.n, f0_est, H, W) : CH_IMIN;
            i64 est_sl = (t0_est != CH_IMAX && t1_est >= t0_est) ? ((t1_est - t0_est) / dt_us + 1) : 1;
            if (s->rb.n / est_sl <= 600000) {
                ch_light_index_build(&s->idx, s->rb.w, s->rb.n, 0, H, W, 1);
                if (s->idx.is_strict_mono) {
                    s->use_rev_idx = 1;
                    s->t_first = s->idx.t_first;
                    if (s->idx.t_first == CH_IMAX || s->idx.t_last == CH_IMIN || s->idx.t_last < s->idx.t_first) {
                        s->n_slices = 0;
                        s->done = 1;
                    } else {
                        s->n_slices = (s->idx.t_last - s->idx.t_first) / dt_us + 1;
                        s->done = 0;
                    }
                    return s;
                }
                ch_light_index_free(&s->idx);
            }
        }

        if constexpr (SINK == 1 && DENOISE == 0 && KEEP_ALL) {
            ch_light_index_build(&s->idx, s->rb.w, s->rb.n, 0, H, W, 1);
            if (s->idx.is_mono) {
                s->use_vox_idx = 1;
                s->t_first = s->idx.t_first;
                if (s->idx.t_first == CH_IMAX || s->idx.t_last == CH_IMIN || s->idx.t_last < s->idx.t_first) {
                    s->n_slices = 0;
                    s->done = 1;
                } else {
                    s->n_slices = (s->idx.t_last - s->idx.t_first) / dt_us + 1;
                    s->done = 0;
                }
                return s;
            }
            ch_light_index_free(&s->idx);
        }

        i64 f0 = ch_find_first_high(s->rb.w, s->rb.n);
        s->pos = f0;
        s->t_first = (f0 < s->rb.n) ? ch_find_first_ts(s->rb.w, s->rb.n, f0, H, W) : CH_IMAX;
        s->done = (s->t_first == CH_IMAX);
        s->wend = s->done ? CH_IMAX : (s->t_first + dt_us);
        int hv0 = (f0 < s->rb.n) ? (int)(s->rb.w[f0] & 0xFFFu) : 0;
        s->prev = (hv0 > 0) ? (hv0 - 1) : 1;
        s->loops = 0; s->base = 0; s->low = 0;
        s->g = 0; s->orig_rv = 0; s->hasvb = 0; s->y_cur_w = 0xFFFFu; s->vbc = 0;
        return s;
    }

    static i64 stream1t_next(WinStream1T *s, float **out_ptr) {
        if (s->done) return -1;
        float *out = s->reuse ? s->ws->out_buf : *out_ptr;
        if (!out) {
            if (!s->fresh_out) s->fresh_out = (float *)malloc(OUT_ELEMS * sizeof(float));
            out = s->fresh_out;
        }
        *out_ptr = out;

        if constexpr (SINK == 0 && DENOISE == 0 && !S16_FITS_L2) {
            if (s->use_rev_idx) {
                if (s->widx >= s->n_slices) { s->done = 1; return -1; }
                i64 wk = s->widx++;
                i64 T0 = s->t_first + wk * s->dt_us;
                i64 T1 = T0 + s->dt_us;
                i64 j0 = 0, j1 = s->idx.nseg;
                ch_index_blocks(&s->idx, T0, T1, &j0, &j1);
                if (j0 < j1) {
                    i64 tref = CH_IMIN;
                    int rc = R::template run_rev_tsurf_segments<1>(&s->idx, j0, j1, T0, T1,
                                s->tau_ms, s->exp_lut, (int)s->lut_cap, s->ws, out, s->reuse, &tref);
                    if (__builtin_expect(rc < 0, 0)) {
                        i64 a = s->idx.f0 + j0 * s->idx.seg;
                        i64 b = s->idx.f0 + j1 * s->idx.seg; if (b > s->rb.n) b = s->rb.n;
                        R::run_range_tsurf_or_voxel(s->rb.w, s->rb.n, a, b, s->idx.ent[j0], T0, T1, T0,
                                s->tau_ms, s->win_ms, s->exp_lut, (int)s->lut_cap, s->ws, out, s->reuse, CH_IMIN);
                    }
                } else {
                    R::clear_prev_out(s->ws, out, s->reuse);
                }
                if (s->widx >= s->n_slices) s->done = 1;
                return wk;
            }
        }

        if constexpr (SINK == 1 && DENOISE == 0 && KEEP_ALL) {
            if (s->use_vox_idx) {
                if (s->widx >= s->n_slices) { s->done = 1; return -1; }
                i64 wk = s->widx++;
                i64 T0 = s->t_first + wk * s->dt_us;
                i64 T1 = T0 + s->dt_us;
                i64 j0 = 0, j1 = s->idx.nseg;
                ch_index_blocks(&s->idx, T0, T1, &j0, &j1);
                if (j0 < j1) {
                    i64 a = s->idx.f0 + j0 * s->idx.seg;
                    i64 b = s->idx.f0 + j1 * s->idx.seg; if (b > s->rb.n) b = s->rb.n;
                    i64 sj = (j1 > j0 + 1) ? (j1 - 2) : j0;
                    i64 sa = s->idx.f0 + sj * s->idx.seg;
                    i64 known_tref = R::find_window_tref_stateless(s->rb.w, s->rb.n, sa, b, s->idx.ent[sj], T0, T1);
                    if (known_tref == CH_IMIN && sj > j0)
                        known_tref = R::find_window_tref_stateless(s->rb.w, s->rb.n, a, sa, s->idx.ent[j0], T0, T1);
                    R::template run_range_tsurf_or_voxel<1>(s->rb.w, s->rb.n, a, b, s->idx.ent[j0], T0, T1, T0,
                            s->tau_ms, s->win_ms, s->exp_lut, (int)s->lut_cap, s->ws, out, s->reuse, known_tref);
                } else {
                    R::clear_prev_out(s->ws, out, s->reuse);
                }
                if (s->widx >= s->n_slices) s->done = 1;
                return wk;
            }
        }

        const i64 win_t0 = s->wend - s->dt_us;
        const i64 win_t1 = s->wend;
        const int use_s16 = (SINK == 0 && s->dt_us <= 60000);
        const int use_d16_win = (USE_D16 && s->dt_us <= 55000);
        const size_t N_TS_PTS = SINGLE_PLANE ? OUT_HW : (2 * OUT_HW);
        const size_t ts_blk_words = ((N_TS_PTS + 31) / 32 + 63) / 64;
        const int fused_s16_clear = (SINK == 0 && use_s16 && s->reuse && s->ws->prev_blk_mode == 1 && s->ws->prev_blk_words == ts_blk_words);
        if (!fused_s16_clear) R::clear_prev_out(s->ws, out, s->reuse);
        u32 d_ep = 0, s_ep = 0;
        int need_d32 = (DENOISE != 0 && !use_d16_win);
        int need_s32 = (SINK == 0 && !use_s16);
        if (need_d32 || need_s32) R::bump_epochs(s->ws, s->dt_us, need_d32, need_s32, d_ep, s_ep);
        const u32 s_key0 = s_ep + 8192u;
        if (use_s16) {
            ch_worker_ensure_surf_u16(s->ws, N_TS_PTS + 64);
            ch_worker_ensure_blk(s->ws, ts_blk_words);
        }
        u16 *d16 = nullptr;
        u32 *d_dirty = nullptr;
        size_t nd_d = 0, d_lim = PAD_N / 4;
        int d_ovf = 0;
        const i64 d_base = win_t0 - DENOISE_DT - 2;
        const u16 dt16 = (u16)DENOISE_DT;
        if (use_d16_win) {
            ch_worker_ensure_denoise_u16(s->ws, PAD_N + 64);
            ch_worker_ensure_ddirty(s->ws, d_lim + 64);
            d16 = s->ws->denoise_u16;
            d_dirty = s->ws->d_dirty;
        }
        u32 *d_ts = s->ws->denoise_ts;
        u32 *s_ts = s->ws->surf_ts;
        u16 *s16 = s->ws->surf_u16;
        u64 *blk = s->ws->blk_dirty;
        u64 *prev_blk = s->ws->prev_blk_dirty;
        u32 *dirty = s->ws->dirty;
        size_t ndirty = 0;
        const u32 dt32 = (u32)DENOISE_DT;
        size_t nev = 0;
        if constexpr (SINK == 1) ch_worker_ensure_ev(s->ws, 65536);
        u32 *ev_pix = s->ws->ev_pix;
        u32 *ev_trel = s->ws->ev_trel;
        size_t ev_cap = s->ws->ev_cap;
        i64 tref = CH_IMIN;

        auto emit_scalar = [&](int x_raw, int y_raw, int p_raw, i64 t_ev) {
            int xm = x_raw - X0, ym = y_raw - Y0, pm = p_raw;
            if constexpr (DENOISE == 3 && SINK == 1) {
                if (use_d16_win) {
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
                        ch_worker_ensure_ev(s->ws, nev + 65536);
                        ev_pix = s->ws->ev_pix; ev_trel = s->ws->ev_trel; ev_cap = s->ws->ev_cap;
                    }
                    ev_pix[nev] = SINGLE_PLANE ? pix : ((pix << 1) | (u32)po);
                    ev_trel[nev] = (u32)(t_ev - win_t0);
                    nev += keep;
                    i64 ntref = (t_ev > tref) ? t_ev : tref;
                    tref = keep ? ntref : tref;
                    return;
                }
            }
            if constexpr (DENOISE == 1 && SINK == 0) {
                if (use_d16_win && use_s16) {
                    size_t pq = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(xm + 1);
                    u16 dk = (u16)(t_ev - d_base);
                    u16 pt = d16[pq];
                    int keep = !(dk < pt || (u16)(dk - pt) < dt16);
                    d16[pq] = keep ? dk : pt;
                    if (__builtin_expect(nd_d < d_lim, 1)) { d_dirty[nd_d] = (u32)pq; nd_d += (size_t)keep; } else d_ovf = 1;
                    int xo = POST_FLIP_X ? (OUT_W - 1 - xm) : xm;
                    int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                    int po = POST_INV_POL ? (pm ^ 1) : pm;
                    u32 idx = SINGLE_PLANE ? (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo)
                                           : (u32)((po ? 0 : OUT_HW) + (size_t)yo * (size_t)OUT_W + (size_t)xo);
                    u16 sk = (u16)(1 + (u32)(t_ev - win_t0));
                    u16 cur = s16[idx];
                    s16[idx] = keep ? sk : cur;
                    blk[idx >> 11] |= ((u64)keep) << ((idx >> 5) & 63);
                    i64 ntref = (t_ev > tref) ? t_ev : tref;
                    tref = keep ? ntref : tref;
                    return;
                }
            }
            if constexpr (DENOISE != 0) {
                size_t pq = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(xm + 1);
                if (use_d16_win) {
                    u16 dk = (u16)(t_ev - d_base);
                    if constexpr (DENOISE == 1) {
                        u16 pt = d16[pq];
                        if (dk < pt || (u16)(dk - pt) < dt16) return;
                        d16[pq] = dk;
                        if (__builtin_expect(nd_d < d_lim, 1)) d_dirty[nd_d++] = (u32)pq; else d_ovf = 1;
                    } else if constexpr (DENOISE == 2) {
                        u16 pt = d16[pq];
                        d16[pq] = dk;
                        if (__builtin_expect(nd_d < d_lim, 1)) d_dirty[nd_d++] = (u32)pq; else d_ovf = 1;
                        if (dk < pt || (u16)(dk - pt) < dt16) return;
                    } else if constexpr (DENOISE == 3) {
                        u16 fl = (u16)(dk - dt16);
                        u16 mx = ch_max8_u16(d16 + pq - STRIDE, d16 + pq, d16 + pq + STRIDE);
                        d16[pq] = dk;
                        if (__builtin_expect(nd_d < d_lim, 1)) d_dirty[nd_d++] = (u32)pq; else d_ovf = 1;
                        if (mx < fl) return;
                    }
                } else {
                    u32 dk = d_ep + (u32)(t_ev - win_t0);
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
                    u16 sk = (u16)(1 + (u32)(t_ev - win_t0));
                    s16[idx] = sk;
                    blk[idx >> 11] |= 1ULL << ((idx >> 5) & 63);
                } else {
                    u32 sk = s_key0 + (u32)(t_ev - win_t0);
                    u32 cur = s_ts[idx];
                    if (cur < s_ep) { dirty[ndirty++] = idx; s_ts[idx] = sk; }
                    else if (sk > cur) s_ts[idx] = sk;
                }
            } else {
                u32 pix = (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo);
                if (__builtin_expect(nev >= ev_cap, 0)) {
                    ch_worker_ensure_ev(s->ws, nev + 65536);
                    ev_pix = s->ws->ev_pix; ev_trel = s->ws->ev_trel; ev_cap = s->ws->ev_cap;
                }
                ev_pix[nev] = SINGLE_PLANE ? pix : ((pix << 1) | (u32)po);
                ev_trel[nev] = (u32)(t_ev - win_t0);
                ++nev;
            }
        };

        auto emit_vec32 = [&](int bx_raw, int y_raw, int p_raw, u32 m, i64 t_ev) {
            if (!m) return;
            if (bx_raw >= X0 && bx_raw + 32 <= X1) {
                int bxm = bx_raw - X0, ym = y_raw - Y0, pm = p_raw;
                u32 mk = m;
                if constexpr (DENOISE != 0) {
                    if (use_d16_win) {
                        u16 dk = (u16)(t_ev - d_base);
                        size_t row_off = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(bxm + 1);
                        u16 *row = d16 + row_off;
                        if constexpr (DENOISE == 1) mk = ch_refr_vec32_kept_u16(row, m, dk, dt16);
                        else if constexpr (DENOISE == 2) mk = ch_refr_vec32_all_u16(row, m, dk, dt16);
                        else if constexpr (DENOISE == 3) mk = ch_baf_vec32_block_u16(row, STRIDE, m, dk, (u16)(dk - dt16));
                        if (!d_ovf) {
                            u32 wr = (DENOISE == 1) ? mk : m;
                            if (nd_d + 32 <= d_lim) {
                                while (wr) { unsigned bit = (unsigned)__builtin_ctz(wr); wr &= wr - 1; d_dirty[nd_d++] = (u32)(row_off + bit); }
                            } else d_ovf = 1;
                        }
                    } else {
                        u32 dk = d_ep + (u32)(t_ev - win_t0);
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
                        u16 sk = (u16)(1 + (u32)(t_ev - win_t0));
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
                        u32 sk = s_key0 + (u32)(t_ev - win_t0);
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
                    u32 pop = (u32)__builtin_popcount(mo);
                    if (__builtin_expect(nev + pop > ev_cap, 0)) {
                        ch_worker_ensure_ev(s->ws, nev + pop + 65536);
                        ev_pix = s->ws->ev_pix; ev_trel = s->ws->ev_trel; ev_cap = s->ws->ev_cap;
                    }
                    u32 trel = (u32)(t_ev - win_t0);
                    u32 mm = mo;
                    while (mm) {
                        unsigned bit = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                        u32 pix = bpix + bit;
                        ev_pix[nev] = SINGLE_PLANE ? pix : ((pix << 1) | (u32)po);
                        ev_trel[nev] = trel;
                        ++nev;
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

        i64 loops = s->loops, base = s->base, low = s->low;
        int prev = s->prev, g = s->g, orig_rv = s->orig_rv, hasvb = s->hasvb;
        u16 y_cur_w = s->y_cur_w;
        u32 vbc = s->vbc;
        i64 tt = base + low;
        __m512i v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev));
        int crossed = 0;

        const u16 *w = s->rb.w;
        const i64 n = s->rb.n;
        i64 i = s->pos;
        while (i < n) {
            if (__builtin_expect(orig_rv && i + 32 <= n && base + 4095 < win_t1, 1)) {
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
                        if (__builtin_expect(i > 0, 1)) {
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
                        u32 t32 = (i + 32 < n) ? (u32)(w[i + 32] >> 12) : 15u;
                        u32 t33 = (i + 33 < n) ? (u32)(w[i + 33] >> 12) : 15u;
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
                    u32 t32 = (i + 32 < n) ? (u32)(w[i + 32] >> 12) : 15u;
                    u32 t33 = (i + 33 < n) ? (u32)(w[i + 33] >> 12) : 15u;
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
                            u32 m = ch_vec_mask_at(w, i + lane, n);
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
            u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
            if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); y_cur_w = orig_rv ? (u16)c : (u16)0xFFFFu; ++i; }
            else if (ty == 2) {
                if (orig_rv && (c & 0x7FFu) < (u32)W) {
                    if (tt >= win_t1) { crossed = 1; break; }
                    int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u);
                    if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1))
                        emit_scalar(x, y, p, tt);
                } ++i;
            } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
            else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                if (orig_rv) {
                    int bx = (int)(vbc & 0x7FFu) + 32 * g;
                    if (hasvb && bx + 32 <= W) {
                        u32 m = ch_vec_mask_at(w, i, n);
                        if (m) {
                            if (tt >= win_t1) { crossed = 1; break; }
                            int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                            if (((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 > X0 && bx < X1)
                                emit_vec32(bx, y, p, m, tt);
                        }
                    }
                    ++g;
                } i += 3;
            } else if (ty == 6) { low = c; tt = base + low; ++i; }
            else if (ty == 8) {
                int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
                base = (loops << 24) | ((i64)hv << 12); tt = base + low;
                v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev)); ++i;
            } else ++i;
        }
        s->pos = i;
        s->loops = loops; s->base = base; s->low = low;
        s->prev = prev; s->g = g; s->orig_rv = orig_rv; s->hasvb = hasvb;
        s->y_cur_w = y_cur_w; s->vbc = vbc;

        if (use_d16_win) {
            if (d_ovf) memset(d16, 0, (PAD_N + 32) * sizeof(u16));
            else for (size_t k = 0; k < nd_d; ++k) d16[d_dirty[k]] = 0;
        }

        if constexpr (SINK == 0) {
            float *op = SINGLE_PLANE ? (out + ACTIVE_PLANE_OFF) : out;
            if (use_s16) {
                const __m512i vzi = _mm512_setzero_si512();
                const __m512 vzf = _mm512_setzero_ps();
                if (tref != CH_IMIN) {
                    u32 tref_k = 1u + (u32)(tref - win_t0);
                    double inv = 0.001 / s->tau_ms;
                    const float *lut = s->exp_lut;
                    u32 lcap = s->lut_cap;
                    alignas(64) u16 vals[32];
                    for (size_t wi = 0; wi < ts_blk_words; ++wi) {
                        u64 bm = blk[wi];
                        u64 pm = fused_s16_clear ? prev_blk[wi] : 0ULL;
                        if (!(bm | pm)) continue;
                        blk[wi] = 0;
                        if (s->reuse) prev_blk[wi] = bm;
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
                                        op[bq + k] = (age < lcap) ? lut[age] : (float)std::exp(-((double)age * inv));
                                    } while (m);
                                }
                            } else {
                                for (size_t q = bq; q < N_TS_PTS; ++q) {
                                    u16 vv = s16[q];
                                    if (vv) {
                                        s16[q] = 0;
                                        u32 age = tref_k - (u32)vv;
                                        op[q] = (age < lcap) ? lut[age] : (float)std::exp(-((double)age * inv));
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (size_t wi = 0; wi < ts_blk_words; ++wi) {
                        u64 pm = fused_s16_clear ? prev_blk[wi] : 0ULL;
                        blk[wi] = 0;
                        if (s->reuse) prev_blk[wi] = 0;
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
                s->ws->prev_blk_mode = s->reuse ? 1 : 0;
                s->ws->prev_blk_words = s->reuse ? ts_blk_words : 0;
                s->ws->prev_ndirty = 0;
                s->ws->prev_vox_used_ev = 0;
            } else {
                if (tref != CH_IMIN) {
                    u32 tref_k = s_key0 + (u32)(tref - win_t0);
                    double inv = 0.001 / s->tau_ms;
                    const float *lut = s->exp_lut;
                    u32 lcap = s->lut_cap;
                    for (size_t k = 0; k < ndirty; ++k) {
                        u32 idx = dirty[k];
                        u32 age = tref_k - s_ts[idx];
                        op[idx] = (age < lcap) ? lut[age] : (float)std::exp(-((double)age * inv));
                    }
                }
                s->ws->prev_ndirty = ndirty;
                s->ws->prev_blk_mode = 0;
                s->ws->prev_blk_words = 0;
            }
        } else {
            size_t b0[16], b1[16];
            for (int b = 0; b < BINS; ++b) { b0[b] = SIZE_MAX; b1[b] = 0; }
            if (tref != CH_IMIN && nev > 0) {
                u32 tref_r = (u32)(tref - win_t0);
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
                        skip = (age > s->win_ms || age < 0.0);
                        if (!skip) {
                            double pos_v = (BINS == 1) ? 0.0 : (1.0 - age / s->win_ms) * (double)(BINS - 1);
                            lo = (int)pos_v;
                            double uw = pos_v - (double)lo;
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
            for (int b = 0; b < BINS; ++b) { s->ws->prev_b0[b] = b0[b]; s->ws->prev_b1[b] = b1[b]; }
            s->ws->prev_vox_used_ev = 1;
            s->ws->prev_vox_single = SINGLE_PLANE;
            s->ws->prev_ndirty = 0;
        }

        i64 ret = s->widx++;
        if (crossed) s->wend += s->dt_us;
        else s->done = 1;
        return ret;
    }

    static void stream1t_close(WinStream1T *s) {
        if (!s) return;
        if (s->reuse && s->ws && s->ws->out_buf) R::clear_prev_out(s->ws, s->ws->out_buf, 1);
        free(s->fresh_out);
        if (s->use_vox_idx || s->use_rev_idx) ch_light_index_free(&s->idx);
        ch_raw_buf_release(&s->rb);
        delete s;
    }

    struct WinBatchMT {
        RawBufC rb;
        ChainIndexC idx;
        i64 dt_us, n_slices;
        double tau_ms, win_ms;
        int nt, reuse;
        const float *exp_lut;
        int lut_cap;
        float *batch_out[CH_MAX_THREADS];
        i64 cur_base;
    };

    struct WaveArg {
        WinBatchMT *ctx;
        i64 w0;
        int count;
        float **outs;
    };

    static void wave_worker(int tid, int nt, void *a_) {
        (void)nt;
        WaveArg *arg = (WaveArg *)a_;
        if (tid >= arg->count) return;
        WinBatchMT *ctx = arg->ctx;
        i64 wk = arg->w0 + tid;
        i64 T0 = ctx->idx.t_first + wk * ctx->dt_us;
        i64 T1 = T0 + ctx->dt_us;
        i64 j0 = 0, j1 = ctx->idx.nseg;
        ch_index_blocks(&ctx->idx, T0, T1, &j0, &j1);
        ChWorkerState *ws = ch_worker_state_get(tid);
        float *out = arg->outs[tid];
        if constexpr (SINK == 0 && DENOISE == 0) {
            i64 wpw = ctx->rb.n / (ctx->n_slices > 0 ? ctx->n_slices : 1);
            if (((!S16_FITS_L2 && wpw <= 600000) || ctx->dt_us > 60000) && ctx->idx.is_strict_mono && j0 < j1) {
                i64 tref = CH_IMIN;
                int rc = R::template run_rev_tsurf_segments<1>(&ctx->idx, j0, j1, T0, T1,
                            ctx->tau_ms, ctx->exp_lut, ctx->lut_cap, ws, out, ctx->reuse, &tref);
                if (__builtin_expect(rc > 0, 1)) return;
            }
        }
        i64 a = ctx->idx.f0 + j0 * ctx->idx.seg;
        i64 b = ctx->idx.f0 + j1 * ctx->idx.seg; if (b > ctx->rb.n) b = ctx->rb.n;
        i64 known_tref = CH_IMIN;
        if constexpr (SINK == 1 && DENOISE == 0 && KEEP_ALL) {
            if (j0 < j1) {
                i64 sj = (j1 > j0 + 1) ? (j1 - 2) : j0;
                i64 sa = ctx->idx.f0 + sj * ctx->idx.seg;
                known_tref = R::find_window_tref_stateless(ctx->rb.w, ctx->rb.n, sa, b, ctx->idx.ent[sj], T0, T1);
                if (known_tref == CH_IMIN && sj > j0)
                    known_tref = R::find_window_tref_stateless(ctx->rb.w, ctx->rb.n, a, sa, ctx->idx.ent[j0], T0, T1);
            }
        }
        if (j0 < j1 && a < b) {
            R::run_range_tsurf_or_voxel(ctx->rb.w, ctx->rb.n, a, b, ctx->idx.ent[j0], T0, T1, T0,
                                        ctx->tau_ms, ctx->win_ms, ctx->exp_lut, ctx->lut_cap,
                                        ws, out, ctx->reuse, known_tref);
        } else {
            R::clear_prev_out(ws, out, ctx->reuse);
        }
    }

    static void clear_worker_fn(int tid, int nt, void *a_) {
        (void)nt; (void)a_;
        ChWorkerState *ws = ch_worker_state_get(tid);
        if (ws->out_buf) R::clear_prev_out(ws, ws->out_buf, 1);
    }

    static WinBatchMT *batchmt_open(const char *path, i64 dt_us, double tau_ms, double win_ms, int nt, int reuse) {
        auto *ctx = new WinBatchMT();
        memset(&ctx->rb, 0, sizeof(ctx->rb));
        ctx->nt = (nt < 1) ? 1 : (nt > CH_MAX_THREADS ? CH_MAX_THREADS : nt);
        if (ch_raw_map(path, 1, &ctx->rb) != 0) { delete ctx; return nullptr; }
        ctx->dt_us = dt_us;
        ctx->tau_ms = tau_ms;
        ctx->win_ms = win_ms;
        ctx->reuse = reuse;
        ctx->cur_base = 0;
        memset(ctx->batch_out, 0, sizeof(ctx->batch_out));
        ch_light_index_build(&ctx->idx, ctx->rb.w, ctx->rb.n, 0, H, W, ctx->nt);
        if (ctx->idx.t_first == CH_IMAX || ctx->idx.t_last == CH_IMIN || ctx->idx.t_last < ctx->idx.t_first) {
            ctx->n_slices = 0;
        } else {
            ctx->n_slices = (ctx->idx.t_last - ctx->idx.t_first) / dt_us + 1;
        }
        if constexpr (SINK == 0) {
            const auto &lut = R::cached_tsurf_lut(tau_ms, (int)(dt_us + 2));
            ctx->exp_lut = lut.data();
            ctx->lut_cap = (int)lut.size();
        } else {
            ctx->exp_lut = nullptr; ctx->lut_cap = 0;
        }
        if (reuse) {
            for (int t = 0; t < ctx->nt; ++t) {
                ChWorkerState *ws = ch_worker_state_get(t);
                ch_worker_ensure_out(ws, OUT_ELEMS, LAYOUT_TAG);
                ctx->batch_out[t] = ws->out_buf;
            }
            ch_pool_run(ctx->nt, clear_worker_fn, nullptr);
        }
        return ctx;
    }

    static int batchmt_next_wave(WinBatchMT *ctx, float **outs_in_out) {
        if (ctx->cur_base >= ctx->n_slices) return 0;
        int cnt = (int)std::min<i64>((i64)ctx->nt, ctx->n_slices - ctx->cur_base);
        if (ctx->reuse) {
            for (int t = 0; t < cnt; ++t) outs_in_out[t] = ctx->batch_out[t];
        }
        WaveArg wa{ctx, ctx->cur_base, cnt, outs_in_out};
        ch_pool_run(cnt, wave_worker, &wa);
        ctx->cur_base += cnt;
        return cnt;
    }

    static void batchmt_close(WinBatchMT *ctx) {
        if (!ctx) return;
        if (ctx->reuse) ch_pool_run(ctx->nt, clear_worker_fn, nullptr);
        ch_light_index_free(&ctx->idx);
        ch_raw_buf_release(&ctx->rb);
        delete ctx;
    }

    struct WholeTsMTArg {
        const ChainIndexC *idx;
        const u16 *w;
        i64 n, j0, j1, t_base;
        double tau_ms;
        const float *exp_lut;
        int lut_cap, nt;
        int use_seen_rev;
        size_t seen_words;
        u32 *priv_ts[CH_MAX_THREADS];
        u32 *priv_any[CH_MAX_THREADS];
        u32 *seen_bits[CH_MAX_THREADS];
        i64 slab_max_t[CH_MAX_THREADS];
        std::vector<ChUncRec> unc[CH_MAX_THREADS];
        i64 global_tref;
        float *out;
    };

    static void whole_ts_mt_clear_seen(int tid, int nt, void *a_) {
        (void)nt;
        WholeTsMTArg *arg = (WholeTsMTArg *)a_;
        if (arg->seen_bits[tid]) memset(arg->seen_bits[tid], 0, arg->seen_words * sizeof(u32));
    }

    static void whole_ts_mt_scan(int tid, int nt, void *a_) {
        WholeTsMTArg *arg = (WholeTsMTArg *)a_;
        const ChainIndexC *idx = arg->idx;
        const u16 *w = arg->w;
        const i64 n = arg->n;
        const i64 nj = arg->j1 - arg->j0;
        const i64 s0 = arg->j0 + nj * tid / nt;
        const i64 s1 = arg->j0 + nj * (tid + 1) / nt;
        u32 *pts = arg->priv_ts[tid];
        const size_t n_pts = (DENOISE == 0) ? (SINGLE_PLANE ? OUT_HW : (2 * OUT_HW)) : ((size_t)MID_H * (size_t)MID_W);
        const i64 t_base = arg->t_base;
        const u32 ep = (DENOISE == 0) ? 8192u : (u32)(DENOISE_DT + 4097);
        const u32 UNC_BIT = 0x80000000u;

        if constexpr (DENOISE == 0) {
            if (arg->use_seen_rev) {
                u32 *seen = arg->seen_bits[tid];
                memset(seen, 0, arg->seen_words * sizeof(u32));
                arg->slab_max_t[tid] = CH_IMIN;
                if (s0 >= s1) return;
                ChWorkerState *ws = ch_worker_state_get(tid);
                ch_worker_ensure_rev_tok(ws, (size_t)idx->seg * 2 + 128);
                ChRevTok *tok = ws->rev_tok;
                i64 local_max = CH_IMIN;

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

                auto push_s = [&](int x_raw, int y_raw, int p_raw, i64 tev, size_t &ntok) {
                    int xm = x_raw - X0, ym = y_raw - Y0, pm = p_raw;
                    int xo = POST_FLIP_X ? (OUT_W - 1 - xm) : xm;
                    int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                    int po = POST_INV_POL ? (pm ^ 1) : pm;
                    u32 q = SINGLE_PLANE ? (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo)
                                         : (u32)((po ? 0 : OUT_HW) + (size_t)yo * (size_t)OUT_W + (size_t)xo);
                    if (!(seen[q >> 5] & (1u << (q & 31)))) tok[ntok++] = {tev, q, 0u};
                };
                auto push_v = [&](int bx_raw, int y_raw, int p_raw, u32 m, i64 tev, size_t &ntok) {
                    if (!m) return;
                    if (bx_raw >= X0 && bx_raw + 32 <= X1) {
                        int bxm = bx_raw - X0, ym = y_raw - Y0, pm = p_raw;
                        int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                        int po = POST_INV_POL ? (pm ^ 1) : pm;
                        int bxo = POST_FLIP_X ? (OUT_W - 32 - bxm) : bxm;
                        u32 mo = POST_FLIP_X ? ch_bitrev32(m) : m;
                        u32 bidx = SINGLE_PLANE ? (u32)((size_t)yo * (size_t)OUT_W + (size_t)bxo)
                                                : (u32)((po ? 0 : OUT_HW) + (size_t)yo * (size_t)OUT_W + (size_t)bxo);
                        u32 wi = bidx >> 5, sh = bidx & 31;
                        u32 sw = sh ? (u32)((((u64)seen[wi + 1] << 32) | (u64)seen[wi]) >> sh) : seen[wi];
                        u32 newly = mo & ~sw;
                        if (newly) tok[ntok++] = {tev, bidx | 0x80000000u, newly};
                    } else {
                        u32 mc = m;
                        if (bx_raw < X0) mc &= ~((1u << (X0 - bx_raw)) - 1u);
                        if (bx_raw + 32 > X1) mc &= ((X1 - bx_raw >= 32) ? 0xFFFFFFFFu : ((1u << (X1 - bx_raw)) - 1u));
                        while (mc) { unsigned bit = (unsigned)__builtin_ctz(mc); mc &= mc - 1; push_s(bx_raw + (int)bit, y_raw, p_raw, tev, ntok); }
                    }
                };
                auto simd_chk = [&](__m256i x16, __m256i y16, u32 k, __m512i &vidx_out) -> u32 {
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

                for (i64 j = s1 - 1; j >= s0; --j) {
                    const ChainEnt &e = idx->ent[j];
                    i64 a = idx->f0 + j * idx->seg, b = a + idx->seg; if (b > n) b = n;
                    if (a >= b) continue;
                    i64 loops = e.loops, base = e.base, low = e.low; int prev = e.hv, g = e.g;
                    int orig_rv = e.has_y && ((e.y_word >> 12) == 0) && ((e.y_word & 0xFFFu) < (u32)H);
                    u16 y_cur_w = orig_rv ? (u16)(e.y_word & 0xFFFu) : (u16)0xFFFFu;
                    int hasvb = e.has_vb; u32 vbc = e.vb_word & 0xFFFu;
                    i64 tt = base + low;
                    __m512i v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev));
                    size_t ntok = 0;
                    i64 i = a;
                    while (i + 32 <= b) {
                        if (__builtin_expect(orig_rv, 1)) {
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
                                        u32 mm = (u32)m_ok;
                                        __m512i v_sel = _mm512_maskz_compress_epi16((__mmask32)mm, v);
                                        __m256i y16_c = _mm256_set1_epi16((short)y_in);
                                        u32 k = (u32)__builtin_popcount(mm);
                                        u32 k0 = k <= 16 ? k : 16;
                                        __m512i vidx0, vidx1;
                                        u32 um0 = simd_chk(_mm512_castsi512_si256(v_sel), y16_c, k0, vidx0);
                                        u32 um1 = (k > 16) ? simd_chk(_mm512_extracti64x4_epi64(v_sel, 1), y16_c, k - 16, vidx1) : 0u;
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
                                    if (__builtin_expect(i > a, 1)) {
                                        __m512i vp1 = _mm512_loadu_si512(w + i - 1);
                                        u32 mpy1 = (u32)_mm512_cmplt_epi16_mask(_mm512_srli_epi16(vp1, 12), z2);
                                        if (__builtin_expect(((u32)m_ok & ~mpy1) == 0, 1)) {
                                            if constexpr (Y0 > 0 || Y1 < H)
                                                m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vp1, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vp1, zY1);
                                            u32 mm = (u32)m_ok;
                                            if (mm) {
                                                __m512i v_sel = _mm512_maskz_compress_epi16((__mmask32)mm, v);
                                                __m512i y_sel = _mm512_maskz_compress_epi16((__mmask32)mm, vp1);
                                                u32 k = (u32)__builtin_popcount(mm);
                                                __m512i vidx0;
                                                u32 um = simd_chk(_mm512_castsi512_si256(v_sel), _mm512_castsi512_si256(y_sel), k, vidx0);
                                                if (__builtin_expect(um != 0, 0)) {
                                                    alignas(64) u32 idxs[16]; _mm512_store_si512(idxs, vidx0);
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
                                            }
                                            i += 32; continue;
                                        }
                                    }
                                    __m512i vy = ch_prop32(v, m_row, y_in, sh0, sh1, sh2, sh3, sh4);
                                    if constexpr (Y0 > 0 || Y1 < H)
                                        m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vy, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vy, zY1);
                                    u32 mm = (u32)m_ok;
                                    if (mm) {
                                        __m512i v_sel = _mm512_maskz_compress_epi16((__mmask32)mm, v);
                                        __m512i y_sel = _mm512_maskz_compress_epi16((__mmask32)mm, vy);
                                        u32 k = (u32)__builtin_popcount(mm);
                                        u32 k0 = k <= 16 ? k : 16;
                                        __m512i vidx0, vidx1;
                                        u32 um0 = simd_chk(_mm512_castsi512_si256(v_sel), _mm512_castsi512_si256(y_sel), k0, vidx0);
                                        u32 um1 = (k > 16) ? simd_chk(_mm512_extracti64x4_epi64(v_sel, 1), _mm512_extracti64x4_epi64(y_sel, 1), k - 16, vidx1) : 0u;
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
                                    }
                                    i += 32; continue;
                                }

                                if (!m_row && (y_in < (u16)Y0 || y_in >= (u16)Y1)) {
                                    u32 t32 = (i + 32 < n) ? (u32)(w[i + 32] >> 12) : 15u;
                                    u32 t33 = (i + 33 < n) ? (u32)(w[i + 33] >> 12) : 15u;
                                    u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                                    u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                                    u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                                    if (m_vb) { unsigned lb = 31u - (unsigned)__builtin_clz(m_vb); hasvb = 1; vbc = w[i + lb] & 0xFFFu; g = (lb < 31u) ? (int)__builtin_popcount(m_vec >> (lb + 1)) : 0; }
                                    else g += (int)__builtin_popcount(m_vec);
                                    i += 32; continue;
                                }
                                __m512i vy = m_row ? ch_prop32(v, m_row, y_in, sh0, sh1, sh2, sh3, sh4) : _mm512_set1_epi16((short)y_in);
                                if constexpr (Y0 > 0 || Y1 < H)
                                    m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vy, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vy, zY1);
                                u32 rem_sng = (u32)m_ok;
                                if (rem_sng) {
                                    __m512i v_sel = _mm512_maskz_compress_epi16((__mmask32)rem_sng, v);
                                    __m512i y_sel = _mm512_maskz_compress_epi16((__mmask32)rem_sng, vy);
                                    u32 k = (u32)__builtin_popcount(rem_sng);
                                    u32 k0 = k <= 16 ? k : 16;
                                    __m512i vidx0, vidx1;
                                    u32 um0 = simd_chk(_mm512_castsi512_si256(v_sel), _mm512_castsi512_si256(y_sel), k0, vidx0);
                                    u32 um1 = (k > 16) ? simd_chk(_mm512_extracti64x4_epi64(v_sel, 1), _mm512_extracti64x4_epi64(y_sel, 1), k - 16, vidx1) : 0u;
                                    u32 um_all = um0 | (um1 << 16);
                                    if (__builtin_expect(um_all == 0, 1)) rem_sng = 0;
                                    else {
                                        __m512i l_sel = _mm512_maskz_compress_epi16((__mmask32)rem_sng, iota16);
                                        alignas(64) u16 ls[32]; _mm512_store_si512(ls, l_sel);
                                        u32 filt = 0;
                                        while (um_all) { unsigned q = (unsigned)__builtin_ctz(um_all); um_all &= um_all - 1; filt |= 1u << ls[q]; }
                                        rem_sng = filt;
                                    }
                                }
                                u32 t32 = (i + 32 < n) ? (u32)(w[i + 32] >> 12) : 15u;
                                u32 t33 = (i + 33 < n) ? (u32)(w[i + 33] >> 12) : 15u;
                                u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                                u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                                u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                                if (!rem_sng && !m_vb) {
                                    int p_b0 = (int)((vbc >> 11) & 1u);
                                    int bx0 = (int)(vbc & 0x7FFu) + 32 * g;
                                    if (!hasvb || !((POL_MASK >> p_b0) & 1) || bx0 >= X1) { g += (int)__builtin_popcount(m_vec); i += 32; continue; }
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
                                            push_s((int)(wd & 0x7FFu), m_row ? (int)yarr[l] : (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v, ntok);
                                        }
                                    }
                                    u32 vb_b = rem_vb & before;
                                    if (vb_b) { unsigned lb = 31u - (unsigned)__builtin_clz(vb_b); hasvb = 1; vbc = w[i + lb] & 0xFFFu; cur_bx = vbc & 0x7FFu; g = 0; rem_vb ^= vb_b; }
                                    int bx = (int)cur_bx; cur_bx += 32u; ++g;
                                    int p_b = (int)((vbc >> 11) & 1u);
                                    int y_l = m_row ? (int)yarr[lane] : (int)y_in;
                                    if (__builtin_expect(hasvb && ((POL_MASK >> p_b) & 1) && y_l >= Y0 && y_l < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1, KEEP_ALL)) {
                                        u32 m = ch_vec_mask_at(w, i + lane, n);
                                        if (m) {
                                            u32 m6b = m_6 & before;
                                            u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                            push_v(bx, y_l, p_b, m, base + (i64)lo_v, ntok);
                                        }
                                    }
                                }
                                while (rem_sng) {
                                    unsigned l = (unsigned)__builtin_ctz(rem_sng); rem_sng &= rem_sng - 1;
                                    u32 wd = w[i + l];
                                    u32 m6b = m_6 & ((1u << l) - 1u);
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    push_s((int)(wd & 0x7FFu), m_row ? (int)yarr[l] : (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v, ntok);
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
                                if (orig_rv) { int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u); if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) push_s(x, y, p, tt, ntok); } ++i;
                            } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                            else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                                if (orig_rv) { int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g; int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                                    if (hasvb && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) { u32 m = ch_vec_mask_at(w, i, n); if (m) push_v(bx, y, p, m, tt, ntok); }
                                } i += 3;
                            } else if (ty == 6) { low = c; tt = base + low; ++i; }
                            else if (ty == 8) { int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv; base = (loops << 24) | ((i64)hv << 12); tt = base + low; v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev)); ++i; }
                            else ++i;
                        }
                    }
                    while (i < b) {
                        u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
                        if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); y_cur_w = orig_rv ? (u16)c : (u16)0xFFFFu; ++i; }
                        else if (ty == 2) {
                            if (orig_rv) { int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u); if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) push_s(x, y, p, tt, ntok); } ++i;
                        } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                        else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                            if (orig_rv) { int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g; int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                                if (hasvb && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) { u32 m = ch_vec_mask_at(w, i, n); if (m) push_v(bx, y, p, m, tt, ntok); }
                            } i += 3;
                        } else if (ty == 6) { low = c; tt = base + low; ++i; }
                        else if (ty == 8) { int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv; base = (loops << 24) | ((i64)hv << 12); tt = base + low; ++i; }
                        else ++i;
                    }
                    for (size_t kk = ntok; kk > 0; --kk) {
                        const ChRevTok &tk = tok[kk - 1];
                        if (tk.t > local_max) local_max = tk.t;
                        u32 kv = ep + (u32)(tk.t - t_base);
                        if (!(tk.idx_flag & 0x80000000u)) {
                            u32 q = tk.idx_flag;
                            u32 wi = q >> 5, bit = 1u << (q & 31);
                            if (!(seen[wi] & bit)) { seen[wi] |= bit; pts[q] = kv; }
                        } else {
                            u32 bidx = tk.idx_flag & 0x7FFFFFFFu;
                            u32 wi = bidx >> 5, sh = bidx & 31;
                            u32 sw = sh ? (u32)((((u64)seen[wi + 1] << 32) | (u64)seen[wi]) >> sh) : seen[wi];
                            u32 rem = tk.mask & ~sw;
                            if (rem) {
                                if (!sh) seen[wi] |= rem;
                                else { u64 sb = ((u64)rem) << sh; seen[wi] |= (u32)sb; seen[wi + 1] |= (u32)(sb >> 32); }
                                while (rem) { unsigned bit = (unsigned)__builtin_ctz(rem); rem &= rem - 1; pts[bidx + bit] = kv; }
                            }
                        }
                    }
                }
                arg->slab_max_t[tid] = local_max;
                return;
            }
        }

        memset(pts, 0, n_pts * sizeof(u32));
        u32 *pany = arg->priv_any[tid];
        if constexpr (DENOISE == 1) {
            memset(pany, 0, n_pts * sizeof(u32));
            arg->unc[tid].clear();
        }
        arg->slab_max_t[tid] = CH_IMIN;
        if (s0 >= s1) return;

        const u32 dt32 = (u32)DENOISE_DT;
        const int is_slab0 = (tid == 0);
        const i64 slab_t_start = (s0 > 0 && idx->segt[s0] != CH_IMIN) ? idx->segt[s0] : t_base;
        i64 local_max = CH_IMIN;
        std::vector<ChUncRec> &unc = arg->unc[tid];

        auto rec_ev = [&](int x_raw, int y_raw, int p_raw, i64 tt) {
            int xm = x_raw - X0, ym = y_raw - Y0, pm = p_raw;
            if constexpr (DENOISE == 0) {
                int xo = POST_FLIP_X ? (OUT_W - 1 - xm) : xm;
                int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                int po = POST_INV_POL ? (pm ^ 1) : pm;
                u32 idx_q = SINGLE_PLANE ? (u32)((size_t)yo * (size_t)OUT_W + (size_t)xo)
                                         : (u32)((po ? 0 : OUT_HW) + (size_t)yo * (size_t)OUT_W + (size_t)xo);
                u32 k = ep + (u32)(tt - t_base);
                if (k > pts[idx_q]) pts[idx_q] = k;
                if (tt > local_max) local_max = tt;
            } else if constexpr (DENOISE == 1) {
                u32 pq = (u32)((size_t)ym * (size_t)MID_W + (size_t)xm);
                u32 k = ep + (u32)(tt - t_base);
                if (is_slab0) {
                    u32 pt = pts[pq];
                    if (pt == 0 || k - pt >= dt32) {
                        pts[pq] = k;
                        if (tt > local_max) local_max = tt;
                    }
                } else {
                    u32 st = pts[pq];
                    if (st == 0) {
                        if (tt - slab_t_start < DENOISE_DT) {
                            unc.push_back({pq, tt});
                            pts[pq] = UNC_BIT | k;
                            pany[pq] = k;
                        } else {
                            pts[pq] = k;
                            if (tt > local_max) local_max = tt;
                        }
                    } else if (!(st & UNC_BIT)) {
                        if (k - st >= dt32) {
                            pts[pq] = k;
                            if (tt > local_max) local_max = tt;
                        }
                    } else {
                        u32 last_any = pany[pq];
                        if (k - last_any >= dt32) {
                            pts[pq] = k;
                            if (tt > local_max) local_max = tt;
                        } else {
                            unc.push_back({pq, tt});
                            pany[pq] = k;
                        }
                    }
                }
            }
        };

        auto rec_vec32 = [&](int bx_raw, int y_raw, int p_raw, u32 m, i64 tt) {
            if (!m) return;
            if constexpr (DENOISE == 0) {
                if (bx_raw >= X0 && bx_raw + 32 <= X1) {
                    int bxm = bx_raw - X0, ym = y_raw - Y0, pm = p_raw;
                    int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                    int po = POST_INV_POL ? (pm ^ 1) : pm;
                    int bxo = POST_FLIP_X ? (OUT_W - 32 - bxm) : bxm;
                    u32 mo = POST_FLIP_X ? ch_bitrev32(m) : m;
                    u32 k = ep + (u32)(tt - t_base);
                    if (tt > local_max) local_max = tt;
                    u32 *dst = pts + (SINGLE_PLANE ? 0 : (po ? 0 : OUT_HW)) + (size_t)yo * (size_t)OUT_W + (size_t)bxo;
                    __m512i vk = _mm512_set1_epi32((int)k);
                    if (mo & 0xFFFFu) {
                        __mmask16 m0 = (__mmask16)mo;
                        __m512i c0 = _mm512_loadu_si512(dst);
                        _mm512_storeu_si512(dst, _mm512_mask_max_epu32(c0, m0, c0, vk));
                    }
                    if (mo >> 16) {
                        __mmask16 m1 = (__mmask16)(mo >> 16);
                        __m512i c1 = _mm512_loadu_si512(dst + 16);
                        _mm512_storeu_si512(dst + 16, _mm512_mask_max_epu32(c1, m1, c1, vk));
                    }
                    return;
                }
            } else if constexpr (DENOISE == 1) {
                if (bx_raw >= X0 && bx_raw + 32 <= X1 && (is_slab0 || tt >= slab_t_start + DENOISE_DT)) {
                    int bxm = bx_raw - X0, ym = y_raw - Y0;
                    u32 *row = pts + (size_t)ym * (size_t)MID_W + (size_t)bxm;
                    __m512i vunc = _mm512_set1_epi32((int)UNC_BIT);
                    int any_unc = 0;
                    if (!is_slab0) {
                        if (m & 0xFFFFu) any_unc |= (int)_mm512_mask_test_epi32_mask((__mmask16)m, _mm512_loadu_si512(row), vunc);
                        if (m >> 16) any_unc |= (int)_mm512_mask_test_epi32_mask((__mmask16)(m >> 16), _mm512_loadu_si512(row + 16), vunc);
                    }
                    if (__builtin_expect(!any_unc, 1)) {
                        u32 k = ep + (u32)(tt - t_base);
                        u32 mk = ch_refr_vec32_kept(row, m, k, dt32);
                        if (mk && tt > local_max) local_max = tt;
                        return;
                    }
                }
            }
            u32 mc = m;
            if (bx_raw < X0) mc &= ~((1u << (X0 - bx_raw)) - 1u);
            if (bx_raw + 32 > X1) mc &= ((X1 - bx_raw >= 32) ? 0xFFFFFFFFu : ((1u << (X1 - bx_raw)) - 1u));
            while (mc) { unsigned bit = (unsigned)__builtin_ctz(mc); mc &= mc - 1; rec_ev(bx_raw + (int)bit, y_raw, p_raw, tt); }
        };

        const __m512i z2 = _mm512_set1_epi16(2), z3 = _mm512_set1_epi16(3), z4 = _mm512_set1_epi16(4), z5 = _mm512_set1_epi16(5);
        const __m512i z6 = _mm512_set1_epi16(6), z8 = _mm512_set1_epi16(8);
        const __m512i zH = _mm512_set1_epi16((short)H), z2047 = _mm512_set1_epi16(2047);
        const __m512i zX0 = _mm512_set1_epi16((short)X0), zX1 = _mm512_set1_epi16((short)X1);
        const __m512i zY0 = _mm512_set1_epi16((short)Y0), zY1 = _mm512_set1_epi16((short)Y1);
        const __m512i z0x800 = _mm512_set1_epi16(0x800);
        const __m512i sh0 = _mm512_load_si512(CH_LUTS.sh[0]), sh1 = _mm512_load_si512(CH_LUTS.sh[1]);
        const __m512i sh2 = _mm512_load_si512(CH_LUTS.sh[2]), sh3 = _mm512_load_si512(CH_LUTS.sh[3]);
        const __m512i sh4 = _mm512_load_si512(CH_LUTS.sh[4]);

        for (i64 j = s0; j < s1; ++j) {
            const ChainEnt &e = idx->ent[j];
            i64 a = idx->f0 + j * idx->seg, b = a + idx->seg; if (b > n) b = n;
            if (a >= b) continue;
            i64 loops = e.loops, base = e.base, low = e.low; int prev = e.hv, g = e.g;
            int orig_rv = e.has_y && ((e.y_word >> 12) == 0) && ((e.y_word & 0xFFFu) < (u32)H);
            u16 y_cur_w = orig_rv ? (u16)(e.y_word & 0xFFFu) : (u16)0xFFFFu;
            int hasvb = e.has_vb; u32 vbc = e.vb_word & 0xFFFu;
            i64 tt = base + low;
            __m512i v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev));

            i64 i = a;
            while (i + 32 <= b) {
                if (__builtin_expect(orig_rv, 1)) {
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
                                u32 mm = (u32)m_ok;
                                while (mm) {
                                    unsigned l = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                                    u32 wd = w[i + l];
                                    u32 m6b = m_6 & ((1u << l) - 1u);
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    rec_ev((int)(wd & 0x7FFu), (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v);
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
                                        rec_ev((int)(wd & 0x7FFu), (int)(w[i + l - 1] & 0xFFFu), (int)((wd >> 11) & 1u), base + (i64)lo_v);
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
                                    rec_ev((int)(wd & 0x7FFu), (int)ya[l], (int)((wd >> 11) & 1u), base + (i64)lo_v);
                                }
                            }
                            i += 32; continue;
                        }

                        if (!m_row && (y_in < (u16)Y0 || y_in >= (u16)Y1)) {
                            u32 t32 = (i + 32 < n) ? (u32)(w[i + 32] >> 12) : 15u;
                            u32 t33 = (i + 33 < n) ? (u32)(w[i + 33] >> 12) : 15u;
                            u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                            u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                            u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                            if (m_vb) { unsigned lb = 31u - (unsigned)__builtin_clz(m_vb); hasvb = 1; vbc = w[i + lb] & 0xFFFu; g = (lb < 31u) ? (int)__builtin_popcount(m_vec >> (lb + 1)) : 0; }
                            else g += (int)__builtin_popcount(m_vec);
                            i += 32; continue;
                        }
                        __m512i vy = m_row ? ch_prop32(v, m_row, y_in, sh0, sh1, sh2, sh3, sh4) : _mm512_set1_epi16((short)y_in);
                        if constexpr (Y0 > 0 || Y1 < H)
                            m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vy, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vy, zY1);
                        u32 t32 = (i + 32 < n) ? (u32)(w[i + 32] >> 12) : 15u;
                        u32 t33 = (i + 33 < n) ? (u32)(w[i + 33] >> 12) : 15u;
                        u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                        u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                        u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                        u32 rem_sng = (u32)m_ok, rem_vec = m_vec, rem_vb = m_vb;
                        if (!rem_sng && !rem_vb) {
                            int p_b0 = (int)((vbc >> 11) & 1u);
                            int bx0 = (int)(vbc & 0x7FFu) + 32 * g;
                            if (!hasvb || !((POL_MASK >> p_b0) & 1) || bx0 >= X1) { g += (int)__builtin_popcount(rem_vec); i += 32; continue; }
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
                                    rec_ev((int)(wd & 0x7FFu), m_row ? (int)yarr[l] : (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v);
                                }
                            }
                            u32 vb_b = rem_vb & before;
                            if (vb_b) { unsigned lb = 31u - (unsigned)__builtin_clz(vb_b); hasvb = 1; vbc = w[i + lb] & 0xFFFu; cur_bx = vbc & 0x7FFu; g = 0; rem_vb ^= vb_b; }
                            int bx = (int)cur_bx; cur_bx += 32u; ++g;
                            int p_b = (int)((vbc >> 11) & 1u), y_l = m_row ? (int)yarr[lane] : (int)y_in;
                            if (__builtin_expect(hasvb && ((POL_MASK >> p_b) & 1) && y_l >= Y0 && y_l < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1, KEEP_ALL)) {
                                u32 m = ch_vec_mask_at(w, i + lane, n);
                                if (m) {
                                    u32 m6b = m_6 & before;
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    rec_vec32(bx, y_l, p_b, m, base + (i64)lo_v);
                                }
                            }
                        }
                        while (rem_sng) {
                            unsigned l = (unsigned)__builtin_ctz(rem_sng); rem_sng &= rem_sng - 1;
                            u32 wd = w[i + l];
                            u32 m6b = m_6 & ((1u << l) - 1u);
                            u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                            rec_ev((int)(wd & 0x7FFu), m_row ? (int)yarr[l] : (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v);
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
                        if (orig_rv) { int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u); if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) rec_ev(x, y, p, tt); } ++i;
                    } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                    else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                        if (orig_rv) { int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g; int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                            if (hasvb && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) { u32 m = ch_vec_mask_at(w, i, n); if (m) rec_vec32(bx, y, p, m, tt); }
                        } i += 3;
                    } else if (ty == 6) { low = c; tt = base + low; ++i; }
                    else if (ty == 8) { int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv; base = (loops << 24) | ((i64)hv << 12); tt = base + low; v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev)); ++i; }
                    else ++i;
                }
            }
            while (i < b) {
                u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
                if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); y_cur_w = orig_rv ? (u16)c : (u16)0xFFFFu; ++i; }
                else if (ty == 2) {
                    if (orig_rv) { int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u); if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) rec_ev(x, y, p, tt); } ++i;
                } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                    if (orig_rv) { int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g; int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                        if (hasvb && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) { u32 m = ch_vec_mask_at(w, i, n); if (m) rec_vec32(bx, y, p, m, tt); }
                    } i += 3;
                } else if (ty == 6) { low = c; tt = base + low; ++i; }
                else if (ty == 8) { int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv; base = (loops << 24) | ((i64)hv << 12); tt = base + low; ++i; }
                else ++i;
            }
        }
        arg->slab_max_t[tid] = local_max;
    }

    static void whole_ts_mt_merge(int tid, int nt, void *a_) {
        WholeTsMTArg *arg = (WholeTsMTArg *)a_;
        const i64 tref = arg->global_tref;
        const i64 t_base = arg->t_base;
        const u32 ep = (DENOISE == 0) ? 8192u : (u32)(DENOISE_DT + 4097);
        const u32 tref_k = ep + (u32)(tref - t_base);
        const float *lut = arg->exp_lut;
        const u32 lcap = (u32)arg->lut_cap;
        const double inv = 0.001 / arg->tau_ms;
        const u32 age_zero = (u32)std::min<double>(4.0e9, 105.0 * arg->tau_ms * 1000.0);
        float *out = arg->out;

        if (tref == CH_IMIN) {
            size_t lo = OUT_ELEMS * (size_t)tid / (size_t)nt;
            size_t hi = OUT_ELEMS * (size_t)(tid + 1) / (size_t)nt;
            memset(out + lo, 0, (hi - lo) * sizeof(float));
            return;
        }

        if constexpr (DENOISE == 0) {
            const int nscan = arg->nt;
            if constexpr (SINGLE_PLANE) {
                const size_t other_off = ACTIVE_PLANE_OFF ? 0 : OUT_HW;
                size_t olo = OUT_HW * (size_t)tid / (size_t)nt;
                size_t ohi = OUT_HW * (size_t)(tid + 1) / (size_t)nt;
                memset(out + other_off + olo, 0, (ohi - olo) * sizeof(float));
            }
            float *op = SINGLE_PLANE ? (out + ACTIVE_PLANE_OFF) : out;
            const size_t n_pts = SINGLE_PLANE ? OUT_HW : (2 * OUT_HW);
            if (arg->use_seen_rev) {
                const size_t nw = (n_pts + 31) / 32;
                const size_t w0 = nw * (size_t)tid / (size_t)nt;
                const size_t w1 = nw * (size_t)(tid + 1) / (size_t)nt;
                const __m512 vzero = _mm512_setzero_ps();
                for (size_t wi = w0; wi < w1; ++wi) {
                    size_t base_q = wi * 32;
                    u32 rem = (base_q + 32 <= n_pts) ? 0xFFFFFFFFu : ((1u << (n_pts - base_q)) - 1u);
                    u32 any_hit = 0;
                    for (int s = nscan - 1; s >= 0; --s) {
                        u32 sv = arg->seen_bits[s][wi];
                        if (sv) {
                            arg->seen_bits[s][wi] = 0;
                            u32 hit = rem & sv;
                            if (hit) {
                                any_hit |= hit;
                                rem &= ~hit;
                                const u32 *pt = arg->priv_ts[s] + base_q;
                                while (hit) {
                                    unsigned b = (unsigned)__builtin_ctz(hit); hit &= hit - 1;
                                    u32 age = tref_k - pt[b];
                                    op[base_q + b] = (age < lcap) ? lut[age] : (age >= age_zero ? 0.0f : (float)std::exp(-((double)age * inv)));
                                }
                            }
                        }
                    }
                    if (!any_hit && base_q + 32 <= n_pts) {
                        _mm512_storeu_ps(op + base_q, vzero);
                        _mm512_storeu_ps(op + base_q + 16, vzero);
                    } else {
                        while (rem) {
                            unsigned b = (unsigned)__builtin_ctz(rem); rem &= rem - 1;
                            op[base_q + b] = 0.0f;
                        }
                    }
                }
                return;
            }
            size_t lo = n_pts * (size_t)tid / (size_t)nt;
            size_t hi = n_pts * (size_t)(tid + 1) / (size_t)nt;
            alignas(64) u32 mxb[16];
            size_t q = lo;
            for (; q + 16 <= hi; q += 16) {
                __m512i vmx = _mm512_loadu_si512(arg->priv_ts[0] + q);
                for (int s = 1; s < nscan; ++s)
                    vmx = _mm512_max_epu32(vmx, _mm512_loadu_si512(arg->priv_ts[s] + q));
                __mmask16 nz = _mm512_cmpneq_epi32_mask(vmx, _mm512_setzero_si512());
                if (!nz) {
                    _mm512_storeu_ps(op + q, _mm512_setzero_ps());
                    continue;
                }
                _mm512_store_si512(mxb, vmx);
                for (int k = 0; k < 16; ++k) {
                    u32 mx = mxb[k];
                    if (mx == 0) op[q + k] = 0.0f;
                    else {
                        u32 age = tref_k - mx;
                        op[q + k] = (age < lcap) ? lut[age] : (age >= age_zero ? 0.0f : (float)std::exp(-((double)age * inv)));
                    }
                }
            }
            for (; q < hi; ++q) {
                u32 mx = 0;
                for (int s = 0; s < nscan; ++s) { u32 v = arg->priv_ts[s][q]; if (v > mx) mx = v; }
                if (mx == 0) op[q] = 0.0f;
                else {
                    u32 age = tref_k - mx;
                    op[q] = (age < lcap) ? lut[age] : (age >= age_zero ? 0.0f : (float)std::exp(-((double)age * inv)));
                }
            }
        } else {
            const int po = POST_INV_POL ? ((POL_MASK == 2) ? 0 : 1) : ((POL_MASK == 2) ? 1 : 0);
            const size_t plane_off = po ? 0 : OUT_HW;
            const size_t other_off = po ? OUT_HW : 0;
            size_t lo = (size_t)MID_H * (size_t)tid / (size_t)nt;
            size_t hi = (size_t)MID_H * (size_t)(tid + 1) / (size_t)nt;
            for (size_t ym = lo; ym < hi; ++ym) {
                size_t yo = POST_FLIP_Y ? ((size_t)(OUT_H - 1) - ym) : ym;
                memset(out + other_off + yo * (size_t)OUT_W, 0, (size_t)OUT_W * sizeof(float));
                float *dst = out + plane_off + yo * (size_t)OUT_W;
                size_t row_base = ym * (size_t)MID_W;
                for (size_t xm = 0; xm < (size_t)MID_W; ++xm) {
                    u32 mx = arg->priv_ts[0][row_base + xm];
                    size_t xo = POST_FLIP_X ? ((size_t)(OUT_W - 1) - xm) : xm;
                    if (mx == 0) dst[xo] = 0.0f;
                    else {
                        u32 age = tref_k - mx;
                        dst[xo] = (age < lcap) ? lut[age] : (age >= age_zero ? 0.0f : (float)std::exp(-((double)age * inv)));
                    }
                }
            }
        }
    }

    struct WholeVoxMTArg {
        const ChainIndexC *idx;
        const u16 *w;
        i64 n, j0, j1, t_base, tref;
        double win_ms;
        int nt, nbands;
        ChThreadFifo *fifos[CH_MAX_THREADS];
        float *out;
    };

    static void whole_vox_route_w(int tid, int nt, void *a_) {
        WholeVoxMTArg *arg = (WholeVoxMTArg *)a_;
        const ChainIndexC *idx = arg->idx;
        const u16 *w = arg->w;
        const i64 n = arg->n;
        const i64 nj = arg->j1 - arg->j0;
        const i64 s0 = arg->j0 + nj * tid / nt, s1 = arg->j0 + nj * (tid + 1) / nt;
        ChThreadFifo *fifo = arg->fifos[tid];
        ch_fifo_reset(fifo, arg->nbands);
        if (s0 >= s1) return;

        ChWorkerState *ws = ch_worker_state_get(tid);
        u32 d_ep = 0, s_ep = 0;
        u16 *d16 = nullptr;
        i64 d_base = 0;
        const u16 dt16 = (u16)DENOISE_DT;
        if constexpr (DENOISE == 3) {
            if constexpr (USE_D16) {
                ch_worker_ensure_denoise_u16(ws, PAD_N + 64);
                d16 = ws->denoise_u16;
                memset(d16, 0, (PAD_N + 32) * sizeof(u16));
                i64 st0 = (tid > 0 && s0 > 0) ? (idx->segt[s0] - DENOISE_DT - 4096) : arg->t_base;
                d_base = st0 - DENOISE_DT - 4098;
            } else {
                R::bump_epochs(ws, 60000000LL, 1, 0, d_ep, s_ep);
            }
        }
        auto maybe_rebase_d16 = [&](i64 t_now) {
            if constexpr (DENOISE == 3 && USE_D16) {
                if (__builtin_expect(t_now - d_base >= 60000, 0)) {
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
        u32 *d_ts = ws->denoise_ts;
        const u32 dt32 = (u32)DENOISE_DT;
        const i64 t_base = arg->t_base;
        const i64 tref = arg->tref;
        const i64 win_us_lim = (i64)std::ceil(arg->win_ms * 1000.0) + 4;
        const i64 t_lo_cut = tref - win_us_lim;
        u32 band_last_age[CH_MAX_BANDS];
        for (int b = 0; b < arg->nbands; ++b) band_last_age[b] = ~0u;

        if constexpr (DENOISE == 3) {
            if (tid > 0 && s0 > 0) {
                i64 slab_t0 = idx->segt[s0];
                i64 seed_t0 = slab_t0 - DENOISE_DT - 4096;
                i64 sj0 = 0, sj1 = s0;
                ch_index_blocks(idx, seed_t0, slab_t0 + 1, &sj0, &sj1);
                if (sj1 > s0) sj1 = s0;
                for (i64 j = sj0; j < sj1; ++j) {
                    const ChainEnt &e = idx->ent[j];
                    i64 a = idx->f0 + j * idx->seg, b = a + idx->seg; if (b > n) b = n;
                    i64 loops = e.loops, base = e.base, low = e.low; int prev = e.hv, g = e.g;
                    int orig_rv = e.has_y && ((e.y_word >> 12) == 0) && ((e.y_word & 0xFFFu) < (u32)H);
                    u32 yv = e.has_y ? (e.y_word & 0xFFFu) : 0;
                    int hasvb = e.has_vb; u32 vbc = e.vb_word & 0xFFFu;
                    i64 tt = base + low;
                    for (i64 i = a; i < b; ) {
                        u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
                        if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); yv = c; ++i; }
                        else if (ty == 2) {
                            if (orig_rv && tt >= seed_t0) {
                                int x = (int)(c & 0x7FFu), y = (int)yv, p = (int)((c >> 11) & 1u);
                                if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) {
                                    if constexpr (USE_D16) {
                                        maybe_rebase_d16(tt);
                                        d16[(size_t)(y - Y0 + 1) * (size_t)STRIDE + (size_t)(x - X0 + 1)] = (u16)(tt - d_base);
                                    } else {
                                        u32 dk = d_ep + (u32)(tt - t_base);
                                        d_ts[(size_t)(y - Y0 + 1) * (size_t)STRIDE + (size_t)(x - X0 + 1)] = dk;
                                    }
                                }
                            } ++i;
                        } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                        else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                            if (orig_rv) {
                                int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                                int p = (int)((vbc >> 11) & 1u), y = (int)yv;
                                if (hasvb && tt >= seed_t0 && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) {
                                    u32 m = ch_vec_mask_at(w, i, n);
                                    if (bx < X0) m &= ~((1u << (X0 - bx)) - 1u);
                                    if (bx + 32 > X1) m &= ((X1 - bx >= 32) ? 0xFFFFFFFFu : ((1u << (X1 - bx)) - 1u));
                                    if constexpr (USE_D16) {
                                        maybe_rebase_d16(tt);
                                        u16 dk = (u16)(tt - d_base);
                                        u16 *row = d16 + (size_t)(y - Y0 + 1) * (size_t)STRIDE + 1;
                                        while (m) { unsigned bit = (unsigned)__builtin_ctz(m); m &= m - 1; row[bx + (int)bit - X0] = dk; }
                                    } else {
                                        u32 dk = d_ep + (u32)(tt - t_base);
                                        u32 *row = d_ts + (size_t)(y - Y0 + 1) * (size_t)STRIDE + 1;
                                        while (m) { unsigned bit = (unsigned)__builtin_ctz(m); m &= m - 1; row[bx + (int)bit - X0] = dk; }
                                    }
                                }
                            } i += 3;
                        } else if (ty == 6) { low = c; tt = base + low; ++i; }
                        else if (ty == 8) { int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv; base = (loops << 24) | ((i64)hv << 12); tt = base + low; ++i; }
                        else ++i;
                    }
                }
            }
        }

        u8 y_band[1024];
        u32 y_row_off[1024];
        const int use_ylut = (OUT_H <= 1024);
        if (use_ylut) {
            for (int y = 0; y < OUT_H; ++y) {
                y_band[y] = (u8)(y / CH_BAND_ROWS);
                y_row_off[y] = (u32)((y % CH_BAND_ROWS) * OUT_W);
            }
        }

        auto push_one = [&](int xm, int ym, int pm, i64 tt) {
            if (tt < t_lo_cut || tt > tref) return;
            int xo = POST_FLIP_X ? (OUT_W - 1 - xm) : xm;
            int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
            int po = POST_INV_POL ? (pm ^ 1) : pm;
            unsigned band = use_ylut ? (unsigned)y_band[yo] : (unsigned)(yo / CH_BAND_ROWS);
            u32 qoff = use_ylut ? (y_row_off[yo] + (u32)xo) : (u32)((yo % CH_BAND_ROWS) * OUT_W + xo);
            u32 key = (qoff << 1) | (u32)po;
            u32 age = (u32)(tref - tt);
            if (age == band_last_age[band]) {
                u32 *dst = ch_fifo_space(fifo, band, 1);
                *dst++ = key | CH_TOK_SAME_AGE;
                fifo->tail[band] = dst;
            } else {
                band_last_age[band] = age;
                u32 *dst = ch_fifo_space(fifo, band, 2);
                *dst++ = key; *dst++ = age;
                fifo->tail[band] = dst;
            }
        };

        auto emit_s = [&](int x_raw, int y_raw, int p_raw, i64 tt) {
            int xm = x_raw - X0, ym = y_raw - Y0, pm = p_raw;
            if constexpr (DENOISE == 3) {
                size_t pq = (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(xm + 1);
                if constexpr (USE_D16) {
                    u16 dk = (u16)(tt - d_base);
                    u16 fl = (u16)(dk - dt16);
                    u16 mx = ch_max8_u16(d16 + pq - STRIDE, d16 + pq, d16 + pq + STRIDE);
                    d16[pq] = dk;
                    if (mx < fl) return;
                } else {
                    u32 dk = d_ep + (u32)(tt - t_base);
                    u32 mx = ch_max8_u32(d_ts + pq - STRIDE, d_ts + pq, d_ts + pq + STRIDE);
                    d_ts[pq] = dk;
                    if (mx < dk - dt32) return;
                }
            }
            push_one(xm, ym, pm, tt);
        };

        auto emit_v = [&](int bx_raw, int y_raw, int p_raw, u32 m, i64 tt) {
            if (!m) return;
            if (bx_raw >= X0 && bx_raw + 32 <= X1) {
                int bxm = bx_raw - X0, ym = y_raw - Y0, pm = p_raw;
                u32 mk = m;
                if constexpr (DENOISE == 3) {
                    if constexpr (USE_D16) {
                        u16 dk = (u16)(tt - d_base);
                        u16 *row = d16 + (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(bxm + 1);
                        mk = ch_baf_vec32_block_u16(row, STRIDE, m, dk, (u16)(dk - dt16));
                    } else {
                        u32 dk = d_ep + (u32)(tt - t_base);
                        u32 *row = d_ts + (size_t)(ym + 1) * (size_t)STRIDE + (size_t)(bxm + 1);
                        mk = ch_baf_vec32_block(row, STRIDE, m, dk, dk - dt32);
                    }
                }
                if (!mk || tt < t_lo_cut || tt > tref) return;
                int yo = POST_FLIP_Y ? (OUT_H - 1 - ym) : ym;
                int po = POST_INV_POL ? (pm ^ 1) : pm;
                int bxo = POST_FLIP_X ? (OUT_W - 32 - bxm) : bxm;
                u32 mo = POST_FLIP_X ? ch_bitrev32(mk) : mk;
                unsigned band = use_ylut ? (unsigned)y_band[yo] : (unsigned)(yo / CH_BAND_ROWS);
                u32 qoff = use_ylut ? (y_row_off[yo] + (u32)bxo) : (u32)((yo % CH_BAND_ROWS) * OUT_W + bxo);
                u32 key = CH_TOK_VECT | (qoff << 1) | (u32)po;
                u32 age = (u32)(tref - tt);
                if (age == band_last_age[band]) {
                    u32 *dst = ch_fifo_space(fifo, band, 2);
                    *dst++ = key | CH_TOK_SAME_AGE; *dst++ = mo;
                    fifo->tail[band] = dst;
                } else {
                    band_last_age[band] = age;
                    u32 *dst = ch_fifo_space(fifo, band, 3);
                    *dst++ = key; *dst++ = age; *dst++ = mo;
                    fifo->tail[band] = dst;
                }
            } else {
                u32 mc = m;
                if (bx_raw < X0) mc &= ~((1u << (X0 - bx_raw)) - 1u);
                if (bx_raw + 32 > X1) mc &= ((X1 - bx_raw >= 32) ? 0xFFFFFFFFu : ((1u << (X1 - bx_raw)) - 1u));
                while (mc) { unsigned bit = (unsigned)__builtin_ctz(mc); mc &= mc - 1; emit_s(bx_raw + (int)bit, y_raw, p_raw, tt); }
            }
        };

        const __m512i z2 = _mm512_set1_epi16(2), z3 = _mm512_set1_epi16(3), z4 = _mm512_set1_epi16(4), z5 = _mm512_set1_epi16(5);
        const __m512i z6 = _mm512_set1_epi16(6), z8 = _mm512_set1_epi16(8);
        const __m512i zH = _mm512_set1_epi16((short)H), z2047 = _mm512_set1_epi16(2047);
        const __m512i zX0 = _mm512_set1_epi16((short)X0), zX1 = _mm512_set1_epi16((short)X1);
        const __m512i zY0 = _mm512_set1_epi16((short)Y0), zY1 = _mm512_set1_epi16((short)Y1);
        const __m512i z0x800 = _mm512_set1_epi16(0x800);
        const __m512i sh0 = _mm512_load_si512(CH_LUTS.sh[0]), sh1 = _mm512_load_si512(CH_LUTS.sh[1]);
        const __m512i sh2 = _mm512_load_si512(CH_LUTS.sh[2]), sh3 = _mm512_load_si512(CH_LUTS.sh[3]);
        const __m512i sh4 = _mm512_load_si512(CH_LUTS.sh[4]);

        for (i64 j = s0; j < s1; ++j) {
            const ChainEnt &e = idx->ent[j];
            i64 a = idx->f0 + j * idx->seg, b = a + idx->seg; if (b > n) b = n;
            if (a >= b) continue;
            i64 loops = e.loops, base = e.base, low = e.low; int prev = e.hv, g = e.g;
            int orig_rv = e.has_y && ((e.y_word >> 12) == 0) && ((e.y_word & 0xFFFu) < (u32)H);
            u16 y_cur_w = orig_rv ? (u16)(e.y_word & 0xFFFu) : (u16)0xFFFFu;
            int hasvb = e.has_vb; u32 vbc = e.vb_word & 0xFFFu;
            i64 tt = base + low;
            __m512i v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev));
            i64 i = a;
            while (i + 32 <= b) {
                if (__builtin_expect(orig_rv, 1)) {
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
                                u32 mm = (u32)m_ok;
                                while (mm) {
                                    unsigned l = (unsigned)__builtin_ctz(mm); mm &= mm - 1;
                                    u32 wd = w[i + l];
                                    u32 m6b = m_6 & ((1u << l) - 1u);
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    emit_s((int)(wd & 0x7FFu), (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v);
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
                                        emit_s((int)(wd & 0x7FFu), (int)(w[i + l - 1] & 0xFFFu), (int)((wd >> 11) & 1u), base + (i64)lo_v);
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
                                    emit_s((int)(wd & 0x7FFu), (int)ya[l], (int)((wd >> 11) & 1u), base + (i64)lo_v);
                                }
                            }
                            i += 32; continue;
                        }

                        if (!m_row && (y_in < (u16)Y0 || y_in >= (u16)Y1)) {
                            u32 t32 = (i + 32 < n) ? (u32)(w[i + 32] >> 12) : 15u;
                            u32 t33 = (i + 33 < n) ? (u32)(w[i + 33] >> 12) : 15u;
                            u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                            u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                            u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                            if (m_vb) { unsigned lb = 31u - (unsigned)__builtin_clz(m_vb); hasvb = 1; vbc = w[i + lb] & 0xFFFu; g = (lb < 31u) ? (int)__builtin_popcount(m_vec >> (lb + 1)) : 0; }
                            else g += (int)__builtin_popcount(m_vec);
                            i += 32; continue;
                        }
                        __m512i vy = m_row ? ch_prop32(v, m_row, y_in, sh0, sh1, sh2, sh3, sh4) : _mm512_set1_epi16((short)y_in);
                        if constexpr (Y0 > 0 || Y1 < H)
                            m_ok &= _mm512_mask_cmpge_epu16_mask(m_ok, vy, zY0) & _mm512_mask_cmplt_epu16_mask(m_ok, vy, zY1);
                        u32 t32 = (i + 32 < n) ? (u32)(w[i + 32] >> 12) : 15u;
                        u32 t33 = (i + 33 < n) ? (u32)(w[i + 33] >> 12) : 15u;
                        u64 f4 = (u64)m_4 | ((u64)(t32 == 4) << 32) | ((u64)(t33 == 4) << 33);
                        u64 f5 = (u64)(u32)_mm512_cmpeq_epi16_mask(ty, z5) | ((u64)(t32 == 5) << 32) | ((u64)(t33 == 5) << 33);
                        u32 m_vec = (u32)(f4 & (f4 >> 1) & (f5 >> 2));
                        u32 rem_sng = (u32)m_ok, rem_vec = m_vec, rem_vb = m_vb;
                        if (!rem_sng && !rem_vb) {
                            int p_b0 = (int)((vbc >> 11) & 1u);
                            int bx0 = (int)(vbc & 0x7FFu) + 32 * g;
                            if (!hasvb || !((POL_MASK >> p_b0) & 1) || bx0 >= X1) { g += (int)__builtin_popcount(rem_vec); i += 32; continue; }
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
                                    emit_s((int)(wd & 0x7FFu), m_row ? (int)yarr[l] : (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v);
                                }
                            }
                            u32 vb_b = rem_vb & before;
                            if (vb_b) { unsigned lb = 31u - (unsigned)__builtin_clz(vb_b); hasvb = 1; vbc = w[i + lb] & 0xFFFu; cur_bx = vbc & 0x7FFu; g = 0; rem_vb ^= vb_b; }
                            int bx = (int)cur_bx; cur_bx += 32u; ++g;
                            int p_b = (int)((vbc >> 11) & 1u), y_l = m_row ? (int)yarr[lane] : (int)y_in;
                            if (__builtin_expect(hasvb && ((POL_MASK >> p_b) & 1) && y_l >= Y0 && y_l < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1, KEEP_ALL)) {
                                u32 m = ch_vec_mask_at(w, i + lane, n);
                                if (m) {
                                    u32 m6b = m_6 & before;
                                    u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                                    emit_v(bx, y_l, p_b, m, base + (i64)lo_v);
                                }
                            }
                        }
                        while (rem_sng) {
                            unsigned l = (unsigned)__builtin_ctz(rem_sng); rem_sng &= rem_sng - 1;
                            u32 wd = w[i + l];
                            u32 m6b = m_6 & ((1u << l) - 1u);
                            u16 lo_v = m6b ? (w[i + (31u - (unsigned)__builtin_clz(m6b))] & 0xFFFu) : lo_in;
                            emit_s((int)(wd & 0x7FFu), m_row ? (int)yarr[l] : (int)y_in, (int)((wd >> 11) & 1u), base + (i64)lo_v);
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
                        if (orig_rv) { int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u); if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) { maybe_rebase_d16(tt); emit_s(x, y, p, tt); } } ++i;
                    } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                    else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                        if (orig_rv) { int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g; int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                            if (hasvb && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) { u32 m = ch_vec_mask_at(w, i, n); if (m) { maybe_rebase_d16(tt); emit_v(bx, y, p, m, tt); } }
                        } i += 3;
                    } else if (ty == 6) { low = c; tt = base + low; ++i; }
                    else if (ty == 8) { int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv; base = (loops << 24) | ((i64)hv << 12); tt = base + low; v_hi_w = _mm512_set1_epi16((short)(0x8000 | prev)); ++i; }
                    else ++i;
                }
            }
            while (i < b) {
                u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
                if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); y_cur_w = orig_rv ? (u16)c : (u16)0xFFFFu; ++i; }
                else if (ty == 2) {
                    if (orig_rv) { int x = (int)(c & 0x7FFu), y = (int)y_cur_w, p = (int)((c >> 11) & 1u); if (x >= X0 && x < X1 && y >= Y0 && y < Y1 && ((POL_MASK >> p) & 1)) { maybe_rebase_d16(tt); emit_s(x, y, p, tt); } } ++i;
                } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
                else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
                    if (orig_rv) { int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g; int p = (int)((vbc >> 11) & 1u), y = (int)y_cur_w;
                        if (hasvb && ((POL_MASK >> p) & 1) && y >= Y0 && y < Y1 && bx + 32 <= W && bx + 32 > X0 && bx < X1) { u32 m = ch_vec_mask_at(w, i, n); if (m) { maybe_rebase_d16(tt); emit_v(bx, y, p, m, tt); } }
                    } i += 3;
                } else if (ty == 6) { low = c; tt = base + low; ++i; }
                else if (ty == 8) { int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv; base = (loops << 24) | ((i64)hv << 12); tt = base + low; ++i; }
                else ++i;
            }
        }
        if constexpr (DENOISE == 3 && USE_D16) {
            memset(d16, 0, (PAD_N + 32) * sizeof(u16));
        }
    }

    static void whole_vox_fold_w(int tid, int nt, void *a_) {
        WholeVoxMTArg *arg = (WholeVoxMTArg *)a_;
        const int nbands = arg->nbands;
        const size_t bpix = (size_t)CH_BAND_ROWS * (size_t)OUT_W;
        const double win_ms = arg->win_ms;
        int b0 = nbands * tid / nt, b1 = nbands * (tid + 1) / nt;
        ChWorkerState *ws = ch_worker_state_get(tid);
        ch_worker_ensure_band(ws, (size_t)BINS * bpix);
        float *st = ws->band_buf;
        for (int band = b0; band < b1; ++band) {
            memset(st, 0, (size_t)BINS * bpix * sizeof(float));
            for (int src_t = 0; src_t < nt; ++src_t) {
                const ChThreadFifo *f = arg->fifos[src_t];
                uintptr_t tail = (uintptr_t)f->tail[band];
                uintptr_t last = (tail - 1) & ~(uintptr_t)(CH_FIFO_PAGE_BYTES - 1);
                const ChFifoPage *pg = &f->pages[band];
                u32 last_age = ~0u;
                int lo = 0, skip = 1, hi_ok = 0;
                float f0p = 0.0f, f1p = 0.0f;
                for (;;) {
                    int is_last = ((uintptr_t)pg == last);
                    unsigned used = is_last ? (unsigned)((tail - last - 8) / sizeof(u32)) : pg->used;
                    const u32 *p = pg->words, *end = p + used;
                    while (p < end) {
                        u32 h = *p++;
                        if (!(h & CH_TOK_SAME_AGE)) {
                            u32 age = *p++;
                            if (age != last_age) {
                                last_age = age;
                                double am = (double)age * 0.001;
                                skip = (am > win_ms || am < 0.0);
                                if (!skip) {
                                    double pos = (BINS == 1) ? 0.0 : (1.0 - am / win_ms) * (double)(BINS - 1);
                                    lo = (int)pos;
                                    double uw = pos - (double)lo;
                                    float u = (float)uw;
                                    f0p = 1.0f - u;
                                    f1p = u;
                                    hi_ok = (uw != 0.0 && lo + 1 < BINS);
                                }
                            }
                        }
                        if (h & CH_TOK_VECT) {
                            u32 m = *p++;
                            if (!skip) {
                                unsigned q = (h & 0x3FFFFFFFu) >> 1;
                                float sgn = (h & 1u) ? 1.0f : -1.0f;
                                float *p0 = (lo >= 0 && lo < BINS) ? (st + (size_t)lo * bpix + q) : nullptr;
                                float *p1 = hi_ok ? (st + (size_t)(lo + 1) * bpix + q) : nullptr;
                                ch_vox_add_vec32(p0, p1, m, sgn * f0p, sgn * f1p);
                            }
                        } else if (!skip) {
                            unsigned q = (h & 0x3FFFFFFFu) >> 1;
                            float sgn = (h & 1u) ? 1.0f : -1.0f;
                            if (lo >= 0 && lo < BINS) st[(size_t)lo * bpix + q] += sgn * f0p;
                            if (hi_ok) st[(size_t)(lo + 1) * bpix + q] += sgn * f1p;
                        }
                    }
                    if (is_last) break;
                    pg = &f->pages[pg->next];
                }
            }
            int row0 = band * CH_BAND_ROWS;
            int nrows = CH_BAND_ROWS;
            if (row0 + nrows > OUT_H) nrows = OUT_H - row0;
            size_t ncopy = (size_t)nrows * (size_t)OUT_W;
            size_t base_q = (size_t)row0 * (size_t)OUT_W;
            for (int bi = 0; bi < BINS; ++bi)
                memcpy(arg->out + (size_t)bi * OUT_HW + base_q, st + (size_t)bi * bpix, ncopy * sizeof(float));
        }
    }

    static int run_whole_ts_mt_index(const ChainIndexC *idx, const RawBufC *rb, double tau_ms, int nt, float *out, i64 hor_guard_us) {
        WholeTsMTArg arg;
        memset(&arg, 0, sizeof(arg));
        arg.idx = idx; arg.w = rb->w; arg.n = rb->n;
        arg.j0 = 0; arg.j1 = idx->nseg;
        arg.t_base = idx->t_first; arg.tau_ms = tau_ms;
        arg.nt = nt; arg.out = out;
        const auto &lut = R::cached_tsurf_lut(tau_ms, 500001);
        arg.exp_lut = lut.data(); arg.lut_cap = (int)lut.size();
        const size_t n_pts = (DENOISE == 0) ? (SINGLE_PLANE ? OUT_HW : (2 * OUT_HW)) : ((size_t)MID_H * (size_t)MID_W);
        arg.use_seen_rev = (DENOISE == 0 && idx->is_strict_mono) ? 1 : 0;
        arg.seen_words = (n_pts + 63) / 32;
        for (int t = 0; t < nt; ++t) {
            ChWorkerState *ws = ch_worker_state_get(t);
            ch_worker_ensure_surf(ws, n_pts + 32);
            ws->surf_epoch = 0;
            arg.priv_ts[t] = ws->surf_ts;
            if (arg.use_seen_rev) {
                ch_worker_ensure_seen(ws, arg.seen_words + 4);
                arg.seen_bits[t] = ws->seen_bits;
            }
            if constexpr (DENOISE == 1) {
                ch_worker_ensure_denoise(ws, n_pts + 32);
                ws->denoise_epoch = 0;
                arg.priv_any[t] = ws->denoise_ts;
            }
        }
        ch_pool_run(nt, whole_ts_mt_scan, &arg);
        if constexpr (DENOISE == 0) {
            i64 gmax = CH_IMIN;
            for (int t = 0; t < nt; ++t) if (arg.slab_max_t[t] > gmax) gmax = arg.slab_max_t[t];
            arg.global_tref = gmax;
            if (hor_guard_us > 0) {
                if (gmax == CH_IMIN || !idx->is_mono || (gmax - idx->t_first) < hor_guard_us) {
                    if (arg.use_seen_rev) ch_pool_run(nt, whole_ts_mt_clear_seen, &arg);
                    return -2;
                }
            }
        } else {
            const u32 ep = (u32)(DENOISE_DT + 4097);
            const u32 UNC_BIT = 0x80000000u;
            u32 *run_ts = arg.priv_ts[0];
            i64 gmax = arg.slab_max_t[0];
            for (int t = 1; t < nt; ++t) {
                for (const ChUncRec &r : arg.unc[t]) {
                    u32 k = ep + (u32)(r.t - arg.t_base);
                    u32 prev_k = run_ts[r.pq];
                    if (prev_k == 0 || k - prev_k >= (u32)DENOISE_DT) {
                        run_ts[r.pq] = k;
                        if (r.t > gmax) gmax = r.t;
                    }
                }
                const u32 *st = arg.priv_ts[t];
                for (size_t q = 0; q < n_pts; ++q) {
                    u32 v = st[q];
                    if (v != 0 && !(v & UNC_BIT)) run_ts[q] = v;
                }
                if (arg.slab_max_t[t] > gmax) gmax = arg.slab_max_t[t];
            }
            arg.global_tref = gmax;
        }
        ch_pool_run(nt, whole_ts_mt_merge, &arg);
        return 0;
    }

    static int run_whole_file(const char *path, double tau_ms, double win_ms, int nt, int reuse, float *out) {
        (void)reuse;
        const int want_tail = (SINK == 0 && DENOISE == 0);
        RawBufC rb;
        if (ch_raw_map(path, want_tail ? 0 : 1, &rb) != 0) return -1;
        i64 f0 = ch_find_first_high(rb.w, rb.n);
        if (f0 >= rb.n) {
            memset(out, 0, OUT_ELEMS * sizeof(float));
            ch_raw_buf_release(&rb);
            return 0;
        }

        if constexpr (SINK == 0 && DENOISE == 0) {
            i64 hor = (i64)std::ceil(105.0 * tau_ms * 1000.0);
            i64 p_hor = f0;
            i64 tw = ch_tail_seek_aligned(rb.w, rb.n, f0, hor, &p_hor);
            if (tw > f0) {
                ChainIndexC tidx;
                ch_light_index_build(&tidx, rb.w, rb.n, tw, H, W, nt <= 1 ? 1 : nt);
                if (tidx.t_first != CH_IMAX && tidx.t_last != CH_IMIN && tidx.is_mono) {
                    if (nt <= 1) {
                        if (tidx.is_strict_mono) {
                            const auto &lut = R::cached_tsurf_lut(tau_ms, 500001);
                            ChWorkerState *ws = ch_worker_state_get(0);
                            size_t saved_ndirty = ws->prev_ndirty;
                            size_t saved_bwords = ws->prev_blk_words;
                            int saved_bmode = ws->prev_blk_mode;
                            i64 tref = CH_IMIN;
                            int rc = R::template run_rev_tsurf_segments<0>(&tidx, 0, tidx.nseg, CH_IMIN, CH_IMAX,
                                        tau_ms, lut.data(), (int)lut.size(), ws, out, 0, &tref, tidx.t_first, hor);
                            ws->prev_ndirty = saved_ndirty;
                            ws->prev_blk_words = saved_bwords;
                            ws->prev_blk_mode = saved_bmode;
                            if (rc == 1) {
                                ch_light_index_free(&tidx);
                                ch_raw_buf_release(&rb);
                                return 0;
                            }
                        }
                    } else {
                        int rc = run_whole_ts_mt_index(&tidx, &rb, tau_ms, nt, out, hor);
                        if (rc == 0) {
                            ch_light_index_free(&tidx);
                            ch_raw_buf_release(&rb);
                            return 0;
                        }
                    }
                }
                ch_light_index_free(&tidx);
                ch_madvise_populate(rb.w + f0, (size_t)(tw - f0) * 2);
            }
        }

        if (nt <= 1) {
            if constexpr (SINK == 0 && DENOISE == 0) {
                ChainIndexC idx;
                ch_light_index_build(&idx, rb.w, rb.n, f0, H, W, 1);
                if (idx.t_first == CH_IMAX || idx.t_last == CH_IMIN) {
                    memset(out, 0, OUT_ELEMS * sizeof(float));
                    ch_light_index_free(&idx);
                    ch_raw_buf_release(&rb);
                    return 0;
                }
                if (idx.is_strict_mono) {
                    const auto &lut = R::cached_tsurf_lut(tau_ms, 500001);
                    ChWorkerState *ws = ch_worker_state_get(0);
                    size_t saved_ndirty = ws->prev_ndirty;
                    size_t saved_bwords = ws->prev_blk_words;
                    int saved_bmode = ws->prev_blk_mode;
                    i64 tref = CH_IMIN;
                    int rc = R::template run_rev_tsurf_segments<0>(&idx, 0, idx.nseg, CH_IMIN, CH_IMAX,
                                tau_ms, lut.data(), (int)lut.size(), ws, out, 0, &tref);
                    ws->prev_ndirty = saved_ndirty;
                    ws->prev_blk_words = saved_bwords;
                    ws->prev_blk_mode = saved_bmode;
                    if (rc == 1) {
                        ch_light_index_free(&idx);
                        ch_raw_buf_release(&rb);
                        return 0;
                    }
                }
                ch_light_index_free(&idx);
            }

            i64 t_first = ch_find_first_ts(rb.w, rb.n, f0, H, W);
            if (t_first == CH_IMAX) {
                memset(out, 0, OUT_ELEMS * sizeof(float));
                ch_raw_buf_release(&rb);
                return 0;
            }
            ChainEnt e0; memset(&e0, 0, sizeof(e0));
            int hv0 = (int)(rb.w[f0] & 0xFFFu);
            e0.hv = (hv0 > 0) ? (hv0 - 1) : 1;
            e0.base = 0;
            const float *lut_p = nullptr;
            int lut_c = 0;
            if constexpr (SINK == 0) {
                const auto &lut = R::cached_tsurf_lut(tau_ms, 500001);
                lut_p = lut.data(); lut_c = (int)lut.size();
            }
            i64 known_tref = CH_IMIN;
            if constexpr (SINK == 1 && (DENOISE == 0 || DENOISE == 3)) {
                i64 delta = 0;
                if (find_last_surviving_fast(rb.w, rb.n, f0, &delta)) {
                    i64 tl = ch_find_last_ts_fast(rb.w, rb.n, f0, H, W);
                    if (tl != CH_IMIN) known_tref = tl - delta;
                }
            }
            ChWorkerState *ws = ch_worker_state_get(0);
            size_t saved_ndirty = ws->prev_ndirty;
            size_t saved_bwords = ws->prev_blk_words;
            int saved_bmode = ws->prev_blk_mode;
            R::template run_range_tsurf_or_voxel<0>(rb.w, rb.n, f0, rb.n, e0, CH_IMIN, CH_IMAX, t_first,
                                        tau_ms, win_ms, lut_p, lut_c, ws, out, 0, known_tref);
            ws->prev_ndirty = saved_ndirty;
            ws->prev_blk_words = saved_bwords;
            ws->prev_blk_mode = saved_bmode;
            ch_raw_buf_release(&rb);
            return 0;
        }

        ChainIndexC idx;
        ch_light_index_build(&idx, rb.w, rb.n, f0, H, W, nt);
        if (idx.t_first == CH_IMAX || idx.t_last == CH_IMIN) {
            memset(out, 0, OUT_ELEMS * sizeof(float));
            ch_light_index_free(&idx);
            ch_raw_buf_release(&rb);
            return 0;
        }

        if constexpr (SINK == 0 && (DENOISE == 0 || (DENOISE == 1 && POL_MASK != 3))) {
            if (!idx.is_mono && DENOISE == 1) {
                ch_light_index_free(&idx);
                ch_raw_buf_release(&rb);
                return run_whole_file(path, tau_ms, win_ms, 1, reuse, out);
            }
            run_whole_ts_mt_index(&idx, &rb, tau_ms, nt, out, 0);
            ch_light_index_free(&idx);
            ch_raw_buf_release(&rb);
            return 0;
        }

        if constexpr (SINK == 1 && (DENOISE == 0 || DENOISE == 3)) {
            i64 delta = 0;
            if (!idx.is_mono || !find_last_surviving_fast(rb.w, rb.n, f0, &delta)) {
                ch_light_index_free(&idx);
                ch_raw_buf_release(&rb);
                return run_whole_file(path, tau_ms, win_ms, 1, reuse, out);
            }
            i64 tref = idx.t_last - delta;
            int nbands = (OUT_H + CH_BAND_ROWS - 1) / CH_BAND_ROWS;
            size_t est_ev = (size_t)(rb.n / 2 + 65536) / (size_t)nt;
            WholeVoxMTArg varg;
            memset(&varg, 0, sizeof(varg));
            varg.idx = &idx; varg.w = rb.w; varg.n = rb.n;
            varg.j0 = 0; varg.j1 = idx.nseg;
            varg.t_base = idx.t_first; varg.tref = tref;
            varg.win_ms = win_ms; varg.nt = nt; varg.nbands = nbands; varg.out = out;
            for (int t = 0; t < nt; ++t) varg.fifos[t] = ch_fifo_get(t, nbands, est_ev);
            ch_pool_run(nt, whole_vox_route_w, &varg);
            ch_pool_run(nt, whole_vox_fold_w, &varg);
            ch_light_index_free(&idx);
            ch_raw_buf_release(&rb);
            return 0;
        }

        ch_light_index_free(&idx);
        ch_raw_buf_release(&rb);
        return run_whole_file(path, tau_ms, win_ms, 1, reuse, out);
    }
};

struct GenOp {
    int kind;
    i64 a, b, c, d;
};

static inline void ch_gen_emit_sink(
    int sink, int out_w, int out_h, int bins, int n_mcts, const double *mcts_ms,
    double tau_ms, double win_ms, i64 tref,
    const std::vector<u32> &ev_xy, const std::vector<u8> &ev_p, const std::vector<i64> &ev_t,
    float *out)
{
    size_t hw = (size_t)out_w * (size_t)out_h;
    int out_c = (sink == 0) ? 2 : (sink == 1 ? bins : (sink == 2 ? 2 : (sink == 3 ? 1 : 2 * n_mcts)));
    memset(out, 0, (size_t)out_c * hw * sizeof(float));
    if (ev_xy.empty() || tref == CH_IMIN) return;
    if (sink == 0) {
        std::vector<i64> lt(2 * hw, CH_IMIN);
        for (size_t k = 0; k < ev_xy.size(); ++k) lt[(ev_p[k] ? 0 : hw) + ev_xy[k]] = ev_t[k];
        double inv = 0.001 / tau_ms;
        for (size_t q = 0; q < 2 * hw; ++q)
            if (lt[q] != CH_IMIN) out[q] = (float)std::exp(-((double)(tref - lt[q]) * inv));
    } else if (sink == 1) {
        for (size_t k = 0; k < ev_xy.size(); ++k) {
            double age = (double)(tref - ev_t[k]) * 0.001;
            if (age > win_ms || age < 0.0) continue;
            double pos = (bins == 1) ? 0.0 : (1.0 - age / win_ms) * (double)(bins - 1);
            int lo = (int)pos;
            double uw = pos - (double)lo;
            float u = (float)uw;
            float sgn = ev_p[k] ? 1.0f : -1.0f;
            if (lo >= 0 && lo < bins) out[(size_t)lo * hw + ev_xy[k]] += sgn * (1.0f - u);
            if (uw != 0.0 && lo + 1 < bins) out[(size_t)(lo + 1) * hw + ev_xy[k]] += sgn * u;
        }
    } else if (sink == 2) {
        for (size_t k = 0; k < ev_xy.size(); ++k) out[(ev_p[k] ? 0 : hw) + ev_xy[k]] += 1.0f;
    } else if (sink == 3) {
        std::vector<i64> lt(hw, CH_IMIN);
        for (size_t k = 0; k < ev_xy.size(); ++k) lt[ev_xy[k]] = ev_t[k];
        double inv = 0.001 / tau_ms;
        for (size_t q = 0; q < hw; ++q)
            if (lt[q] != CH_IMIN) out[q] = (float)std::exp(-((double)(tref - lt[q]) * inv));
    } else if (sink == 4) {
        std::vector<i64> lt(2 * hw, CH_IMIN);
        for (size_t k = 0; k < ev_xy.size(); ++k) lt[(ev_p[k] ? hw : 0) + ev_xy[k]] = ev_t[k];
        for (int ci = 0; ci < 2; ++ci) {
            const i64 *src = lt.data() + (size_t)ci * hw;
            for (int mi = 0; mi < n_mcts; ++mi) {
                double w_us = mcts_ms[mi] * 1000.0;
                float *op = out + (size_t)(ci * n_mcts + mi) * hw;
                for (size_t q = 0; q < hw; ++q) {
                    if (src[q] != CH_IMIN) {
                        double ag = (double)(tref - src[q]);
                        if (ag < w_us) op[q] = (float)(1.0 - ag / w_us);
                    }
                }
            }
        }
    }
}

static inline int ch_gen_run_whole(
    const char *path, int W, int H, int n_ops, const GenOp *ops,
    int sink, int out_w, int out_h, int bins, int n_mcts, const double *mcts_ms,
    double tau_ms, double win_ms, int reuse, float *out)
{
    (void)reuse;
    RawBufC rb;
    if (ch_raw_map(path, 1, &rb) != 0) return -1;
    i64 f0 = ch_find_first_high(rb.w, rb.n);
    int out_c = (sink == 0) ? 2 : (sink == 1 ? bins : (sink == 2 ? 2 : (sink == 3 ? 1 : 2 * n_mcts)));
    if (f0 >= rb.n) {
        memset(out, 0, (size_t)out_c * (size_t)out_w * (size_t)out_h * sizeof(float));
        ch_raw_buf_release(&rb);
        return 0;
    }
    int hv0 = (int)(rb.w[f0] & 0xFFFu);
    int prev = (hv0 > 0) ? (hv0 - 1) : 1;
    i64 loops = 0, base = 0, low = 0;
    int orig_rv = 0, hasvb = 0, g = 0; u32 yv = 0, vbc = 0;
    std::vector<u32> ev_xy; std::vector<u8> ev_p; std::vector<i64> ev_t;
    std::vector<std::vector<i64>> d_grids(n_ops);
    std::vector<int> d_strides(n_ops, 0);
    std::vector<i64> dec_cnt(n_ops, 0);
    int cw0 = W, ch0 = H;
    for (int oi = 0; oi < n_ops; ++oi) {
        const GenOp &op = ops[oi];
        if (op.kind == 0) { cw0 = (int)op.c; ch0 = (int)op.d; }
        else if (op.kind == 5 || op.kind == 6 || op.kind == 7) {
            d_strides[oi] = cw0 + 2;
            d_grids[oi].assign((size_t)(ch0 + 2) * (size_t)(cw0 + 2), CH_IMIN);
        } else if (op.kind == 10) { std::swap(cw0, ch0); }
        else if (op.kind == 11 && ((op.a & 3) == 1 || (op.a & 3) == 3)) { std::swap(cw0, ch0); }
    }
    i64 tref = CH_IMIN;
    auto push = [&](int x, int y, int p, i64 t) {
        int cw = W, ch = H;
        for (int oi = 0; oi < n_ops; ++oi) {
            const GenOp &op = ops[oi];
            if (op.kind == 0) {
                if (x < op.a || x >= op.a + op.c || y < op.b || y >= op.b + op.d) return;
                x -= (int)op.a; y -= (int)op.b; cw = (int)op.c; ch = (int)op.d;
            } else if (op.kind == 1) { if (p != (int)op.a) return; }
            else if (op.kind == 2) { p ^= 1; }
            else if (op.kind == 3) { x = cw - 1 - x; }
            else if (op.kind == 4) { y = ch - 1 - y; }
            else if (op.kind == 5) {
                size_t pq = (size_t)(y + 1) * (size_t)d_strides[oi] + (size_t)(x + 1);
                i64 pr = d_grids[oi][pq];
                if (pr != CH_IMIN && t - pr < op.a) return;
                d_grids[oi][pq] = t;
            } else if (op.kind == 6) {
                size_t pq = (size_t)(y + 1) * (size_t)d_strides[oi] + (size_t)(x + 1);
                i64 pr = d_grids[oi][pq];
                d_grids[oi][pq] = t;
                if (pr != CH_IMIN && t - pr < op.a) return;
            } else if (op.kind == 7) {
                int st = d_strides[oi];
                size_t pq = (size_t)(y + 1) * (size_t)st + (size_t)(x + 1);
                i64 *dg = d_grids[oi].data();
                i64 mx = dg[pq - st - 1];
                i64 vv;
                vv = dg[pq - st]; if (vv > mx) mx = vv;
                vv = dg[pq - st + 1]; if (vv > mx) mx = vv;
                vv = dg[pq - 1]; if (vv > mx) mx = vv;
                vv = dg[pq + 1]; if (vv > mx) mx = vv;
                vv = dg[pq + st - 1]; if (vv > mx) mx = vv;
                vv = dg[pq + st]; if (vv > mx) mx = vv;
                vv = dg[pq + st + 1]; if (vv > mx) mx = vv;
                dg[pq] = t;
                if (mx == CH_IMIN || t - mx > op.a) return;
            } else if (op.kind == 8) {
                i64 ix = dec_cnt[oi]++;
                if (op.a > 1 && (ix % op.a) != 0) return;
            } else if (op.kind == 9) {
                x += (int)op.a; y += (int)op.b;
                if (x < 0 || x >= cw || y < 0 || y >= ch) return;
            } else if (op.kind == 10) {
                std::swap(x, y); std::swap(cw, ch);
            } else if (op.kind == 11) {
                int rk = (int)(op.a & 3);
                if (rk == 1) { int nx = y, ny = cw - 1 - x; x = nx; y = ny; std::swap(cw, ch); }
                else if (rk == 2) { x = cw - 1 - x; y = ch - 1 - y; }
                else if (rk == 3) { int nx = ch - 1 - y, ny = x; x = nx; y = ny; std::swap(cw, ch); }
            } else if (op.kind == 12) {
                t += op.a;
            }
        }
        ev_xy.push_back((u32)((size_t)y * (size_t)out_w + (size_t)x));
        ev_p.push_back((u8)p);
        ev_t.push_back(t);
        if (t > tref) tref = t;
    };
    const u16 *w = rb.w; i64 n = rb.n;
    for (i64 i = f0; i < n; ) {
        u32 wd = w[i], ty = wd >> 12, c = wd & 0xFFFu;
        if (ty <= 1) { orig_rv = (ty == 0) && (c < (u32)H); yv = c; ++i; }
        else if (ty == 2) {
            if (orig_rv && (c & 0x7FFu) < (u32)W) push((int)(c & 0x7FFu), (int)yv, (int)((c >> 11) & 1u), base + low);
            ++i;
        } else if (ty == 3) { hasvb = 1; vbc = c; g = 0; ++i; }
        else if (ty == 4 && i + 2 < n && (w[i+1]>>12)==4 && (w[i+2]>>12)==5) {
            if (orig_rv) {
                int bx = (int)(vbc & 0x7FFu) + 32 * g; ++g;
                if (hasvb && bx + 32 <= W) {
                    u32 m = ch_vec_mask_at(w, i, n);
                    int p = (int)((vbc >> 11) & 1u);
                    while (m) { unsigned bit = (unsigned)__builtin_ctz(m); m &= m - 1; push(bx + (int)bit, (int)yv, p, base + low); }
                }
            } i += 3;
        } else if (ty == 6) { low = c; ++i; }
        else if (ty == 8) {
            int hv = (int)c; if (prev >= hv + 2048) ++loops; if (hv != prev) low = 0; prev = hv;
            base = (loops << 24) | ((i64)hv << 12); ++i;
        } else ++i;
    }
    ch_gen_emit_sink(sink, out_w, out_h, bins, n_mcts, mcts_ms, tau_ms, win_ms, tref, ev_xy, ev_p, ev_t, out);
    ch_raw_buf_release(&rb);
    return 0;
}
