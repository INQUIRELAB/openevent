#!/usr/bin/env python3
import argparse, bisect, glob, json, math, multiprocessing as mp, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_manski_exact as R

MODELS = R.MODELS
CLASSES = R.CLASSES
THR = np.array(R.IOU_GRID)
STRATS = ["dualconf", "hurtA", "helpB", "dualcount"]
LCAP = math.log(1.4)
ATOL = 8500
TOL = 1e-9
CELLS = []
KIN = {}
NOM = {}
VER = {}
GRID = np.array([(a, b, s, t) for a in (0, -1, 1) for b in (0, -1, 1) for s in (0, -1, 1) for t in (0, -1, 1)], np.float64)
NC = len(GRID) + len(MODELS)


def iou_mat(p, g):
    ix = np.clip(np.minimum(p[:, None, 2], g[None, :, 2]) - np.maximum(p[:, None, 0], g[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(p[:, None, 3], g[None, :, 3]) - np.maximum(p[:, None, 1], g[None, :, 1]), 0, None)
    inter = ix * iy
    ap = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    return inter / np.maximum(1e-9, ap[:, None] + ag[None, :] - inter)


def greedy_hits(iou):
    K, G = iou.shape
    dh = np.zeros((K, len(THR)), np.int8)
    if G == 0 or K == 0:
        return dh
    matched = np.zeros((len(THR), G), bool)
    ar = np.arange(len(THR))
    for k in range(K):
        row = iou[k]
        if row.max() < THR[0]:
            continue
        ok = (row[None, :] >= THR[:, None]) & ~matched
        if not ok.any():
            continue
        vals = np.where(ok, row[None, :], -1.0)
        j = vals.argmax(1)
        has = vals[ar, j] >= 0
        matched[ar[has], j[has]] = True
        dh[k, has] = 1
    return dh


def keep_filter(x):
    w = x[:, 2] - x[:, 0]; h = x[:, 3] - x[:, 1]
    return (w >= 10.0) & (h >= 10.0) & (np.sqrt(w * w + h * h) >= 30.0)


def ap_of(m, boxes, refilter=False):
    aps = []
    for c in CLASSES:
        dhs, scs, ngt = [], [], 0
        for cell, x in zip(CELLS, boxes):
            if cell["c"] != c:
                continue
            if refilter and len(x):
                x = x[keep_filter(x)]
            ngt += len(x)
            p, s_ = cell["p"][m]
            if len(p) == 0:
                continue
            dhs.append(greedy_hits(iou_mat(p, x)) if len(x) else np.zeros((len(p), len(THR)), np.int8))
            scs.append(s_)
        if not dhs or ngt == 0:
            aps.append(0.0)
            continue
        dh = np.concatenate(dhs); sc = np.concatenate(scs)
        order = np.argsort(-sc, kind="stable")
        cs = np.cumsum(dh[order].astype(np.int64), axis=0)
        aps.append(float(np.mean([R.coco_ap_from_hits(cs[:, t], ngt) for t in range(len(THR))])))
    return float(np.mean(aps)) * 100.0


def to_xyxy(cx, cy, w, h):
    return np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], -1)


def may_must_wh(preds_xyxy, gts_xyxy, rx, ry, iou_thr, swlo, swhi, shlo, shhi):
    K = len(preds_xyxy); G = len(gts_xyxy)
    if K == 0 or G == 0:
        z = np.zeros((K, G))
        return [[] for _ in range(K)], [[] for _ in range(K)], z, z
    px1, py1, px2, py2 = preds_xyxy[:, 0:1], preds_xyxy[:, 1:2], preds_xyxy[:, 2:3], preds_xyxy[:, 3:4]
    pw = np.maximum(0.0, px2 - px1); ph = np.maximum(0.0, py2 - py1)
    pcx = 0.5 * (px1 + px2); pcy = 0.5 * (py1 + py2)
    gx1, gy1, gx2, gy2 = gts_xyxy[None, :, 0], gts_xyxy[None, :, 1], gts_xyxy[None, :, 2], gts_xyxy[None, :, 3]
    gw0 = np.maximum(1e-6, gx2 - gx1); gh0 = np.maximum(1e-6, gy2 - gy1)
    dx = np.abs(pcx - 0.5 * (gx1 + gx2)); dy = np.abs(pcy - 0.5 * (gy1 + gy2))
    dx_min = np.maximum(0.0, dx - rx); dy_min = np.maximum(0.0, dy - ry)
    dx_max = dx + rx; dy_max = dy + ry
    w_lo, w_hi, h_lo, h_hi = gw0 * swlo, gw0 * swhi, gh0 * shlo, gh0 * shhi
    w_c = (w_lo, w_hi, np.clip(pw, w_lo, w_hi), np.clip(pw - 2 * dx_min, w_lo, w_hi), np.clip(pw + 2 * dx_min, w_lo, w_hi))
    h_c = (h_lo, h_hi, np.clip(ph, h_lo, h_hi), np.clip(ph - 2 * dy_min, h_lo, h_hi), np.clip(ph + 2 * dy_min, h_lo, h_hi))
    best = np.zeros((K, G))
    for gw in w_c:
        ix = np.maximum(0.0, np.minimum(np.minimum(pw, gw), 0.5 * (pw + gw) - dx_min))
        for gh in h_c:
            iy = np.maximum(0.0, np.minimum(np.minimum(ph, gh), 0.5 * (ph + gh) - dy_min))
            inter = ix * iy
            best = np.maximum(best, inter / np.maximum(1e-9, pw * ph + gw * gh - inter))
    worst = np.ones((K, G))
    for gw in (w_lo, w_hi):
        ix = np.maximum(0.0, np.minimum(np.minimum(pw, gw), 0.5 * (pw + gw) - dx_max))
        for gh in (h_lo, h_hi):
            iy = np.maximum(0.0, np.minimum(np.minimum(ph, gh), 0.5 * (ph + gh) - dy_max))
            inter = ix * iy
            worst = np.minimum(worst, inter / np.maximum(1e-9, pw * ph + gw * gh - inter))
    may = [np.flatnonzero(best[i] >= iou_thr).tolist() for i in range(K)]
    must = [np.flatnonzero(worst[i] >= iou_thr).tolist() for i in range(K)]
    return may, must, best, worst


def marginal_ap(frames, iou_thr):
    n_gt_tot = 0; per_img = []; ev = []
    for img_idx, (pxy, sc, cxy, rx, ry, swlo, swhi, shlo, shhi, gtrue) in enumerate(frames):
        G = len(cxy); n_gt_tot += G; K = len(pxy)
        if K == 0:
            per_img.append(None); continue
        may, must, _, _ = may_must_wh(pxy, cxy, rx, ry, iou_thr, swlo, swhi, shlo, shhi)
        iou_true = iou_mat(pxy, gtrue) if G else np.zeros((K, 0))
        du = np.zeros(K, np.int8); dl = np.zeros(K, np.int8); dh = np.zeros(K, np.int8)
        if G > 0:
            match_gt = [-1] * G

            def try_aug(u, seen):
                for g in may[u]:
                    if seen[g]:
                        continue
                    seen[g] = True
                    if match_gt[g] == -1 or try_aug(match_gt[g], seen):
                        match_gt[g] = u
                        return True
                return False
            guaranteed = set(); matched0 = [False] * G
            for lk in range(K):
                if try_aug(lk, [False] * G):
                    du[lk] = 1
                if len(may[lk]) == 1 and len(must[lk]) == 1 and may[lk][0] == must[lk][0]:
                    g = must[lk][0]
                    if g not in guaranteed:
                        guaranteed.add(g); dl[lk] = 1
                row = iou_true[lk]; bj = -1; bv = iou_thr - 1e-12
                for g in range(G):
                    if not matched0[g] and row[g] >= iou_thr and row[g] > bv:
                        bv = float(row[g]); bj = g
                if bj >= 0:
                    matched0[bj] = True; dh[lk] = 1
        per_img.append((du, dl, dh))
        for lk in range(K):
            ev.append((float(sc[lk]), img_idx, lk))
    if n_gt_tot == 0 or not ev:
        return 0.0, 0.0, 0.0
    ev.sort(key=lambda x: -x[0])
    du_g = np.array([per_img[i][0][k] for _, i, k in ev], np.int64)
    dl_g = np.array([per_img[i][1][k] for _, i, k in ev], np.int64)
    dh_g = np.array([per_img[i][2][k] for _, i, k in ev], np.int64)
    u = np.cumsum(du_g); l = np.minimum(u, np.cumsum(dl_g)); h = np.cumsum(dh_g)
    return R.coco_ap_from_hits(l, n_gt_tot), R.coco_ap_from_hits(h, n_gt_tot), R.coco_ap_from_hits(u, n_gt_tot)


def prof(u, a, q, s1, s2, A):
    return a * u + q * A * (0.5 * u * u - (np.clip(u - s1, 0, None) ** 2 - np.clip(u - s2, 0, None) ** 2))


def dprof(u, a, q, s1, s2, A):
    return a + q * A * (u - 2.0 * (np.clip(u - s1, 0, None) - np.clip(u - s2, 0, None)))


def c2_track(ks, ta, V, Ax, Ay, vstat):
    n = len(ks)
    if n < 2:
        return {}, None
    D = np.diff(ta) / 1e6
    iv = np.diff(ks) == 1
    sig = np.diff(V[:, :2], axis=0) / D[:, None]
    A = np.array([Ax, Ay])
    vL = sig.copy(); vR = sig.copy()
    if n > 2:
        jn = iv[:-1] & iv[1:]
        ds = sig[1:] - sig[:-1]
        ok = (np.abs(ds) <= A * np.minimum(D[:-1], D[1:])[:, None] / 2.0) & jn[:, None]
        nec = np.abs(ds) <= A * (D[:-1] + D[1:])[:, None] / 2.0
        vstat["junctions"] += int(jn.sum())
        vstat["junctions_c1_both"] += int((ok.all(1) & jn).sum())
        vstat["junctions_axis"] += 2 * int(jn.sum())
        vstat["junctions_c1_axis"] += int(ok.sum())
        vstat["junctions_no_c1_exists_axis"] += int((~nec & jn[:, None]).sum())
        avg = 0.5 * (sig[:-1] + sig[1:])
        vR[:-1] = np.where(ok, avg, vR[:-1])
        vL[1:] = np.where(ok, avg, vL[1:])
    idx = np.flatnonzero(iv)
    if len(idx) == 0:
        return {}, None
    a = vL[idx] - sig[idx]; b = vR[idx] - sig[idx]; Di = D[idx][:, None]
    d_up = 0.5 * (Di - (b - a) / A)
    x_up = (a * Di + 0.5 * A * Di * Di + A * d_up * d_up) / (2 * A * d_up)
    d_dn = 0.5 * (Di + (b - a) / A)
    x_dn = (0.5 * Di * Di - a * Di / A + d_dn * d_dn) / (2 * d_dn)
    s1u = Di - x_up; s2u = s1u + d_up; s1d = Di - x_dn; s2d = s1d + d_dn
    tol = 1e-9
    assert (d_up > 0).all() and (d_dn > 0).all() and (s1u >= -tol).all() and (s2u <= Di + tol).all() and (s1d >= -tol).all() and (s2d <= Di + tol).all()
    Ab = np.broadcast_to(A, a.shape)
    arr = np.stack([a, b, s1u, s2u, s1d, s2d, Ab], -1)
    u = Di[:, :, None] * np.linspace(0.0, 1.0, 129)[None, None, :]
    h = Di[:, :, None] / 128.0
    env = 0.5 * A[None, :, None] * u * (Di[:, :, None] - u)
    for q, s1, s2 in ((1.0, s1u, s2u), (-1.0, s1d, s2d)):
        e = prof(u, a[..., None], q, s1[..., None], s2[..., None], A[None, :, None])
        vstat["max_env_excess_px"] = max(vstat["max_env_excess_px"], float((np.abs(e) - env).max()))
        vstat["max_end_pos_err_px"] = max(vstat["max_end_pos_err_px"], float(np.abs(e[..., -1]).max()))
        vstat["max_end_vel_err"] = max(vstat["max_end_vel_err"], float(np.abs(dprof(Di, a, q, s1, s2, A) - b).max()), float(np.abs(dprof(0.0 * Di, a, q, s1, s2, A) - a).max()))
        vstat["max_d2_over_A"] = max(vstat["max_d2_over_A"], float((np.abs(e[..., 2:] - 2 * e[..., 1:-1] + e[..., :-2]) / (h * h) / A[None, :, None]).max()))
    vstat["intervals_axis_checked"] += 2 * len(idx)
    return {int(k): r for r, k in enumerate(ks[idx])}, arr.tolist()


class Raw:
    def __init__(self, path):
        a = np.load(path)
        a = a[a["class_id"] <= 2]
        self.a = a
        self.t = a["t"].astype(np.int64)
        self.ut = np.unique(self.t)
        self.tr = {}
        tid = a["track_id"].astype(np.int64)
        o = np.lexsort((self.t, tid))
        a2 = a[o]; t2 = self.t[o]; tid2 = tid[o]
        cut = np.flatnonzero(np.diff(tid2)) + 1
        for s, e in zip(np.r_[0, cut], np.r_[cut, len(a2)]):
            r = a2[s:e]
            w = r["w"].astype(np.float64) * 0.5; h = r["h"].astype(np.float64) * 0.5
            cx = r["x"].astype(np.float64) * 0.5 + 0.5 * w; cy = r["y"].astype(np.float64) * 0.5 + 0.5 * h
            tt, ui = np.unique(t2[s:e], return_index=True)
            self.tr[int(tid2[s])] = dict(t=tt, v=np.stack([cx, cy, np.log(np.maximum(w, 1e-6)), np.log(np.maximum(h, 1e-6))], 1)[ui], c=int(np.bincount(r["class_id"]).argmax()))
        self.cache = {}

    def anchors(self, tid, Tu, AX, AY, vstat):
        key = (tid, Tu)
        if key in self.cache:
            return self.cache[key]
        tr = self.tr.get(tid)
        res = None
        if tr is not None:
            t = tr["t"]
            k0 = -((-(int(t[0]) - ATOL)) // Tu); k1 = (int(t[-1]) + ATOL) // Tu
            if k1 >= k0:
                ks = np.arange(k0, k1 + 1, dtype=np.int64); kt = ks * Tu
                j = np.searchsorted(t, kt)
                jr = np.clip(j, 0, len(t) - 1); jl = np.clip(j - 1, 0, len(t) - 1)
                j = np.where(np.abs(t[jl] - kt) <= np.abs(t[jr] - kt), jl, jr)
                ok = np.abs(t[j] - kt) <= ATOL
                if ok.any():
                    K_, TA, VV = ks[ok], t[j][ok], tr["v"][j][ok]
                    m, arr = c2_track(K_, TA, VV, AX, AY, vstat)
                    res = (K_.tolist(), TA.tolist(), VV.tolist(), m, arr)
        self.cache[key] = res
        return res

    def match(self, t, g, c):
        j = np.argmin(np.abs(self.ut - t))
        out = np.full(len(g), -1, np.int64)
        if abs(int(self.ut[j]) - t) > 2000:
            return out, None
        tr = int(self.ut[j])
        r = self.a[self.t == tr]
        r = r[r["class_id"] == c]
        if len(r) == 0:
            return out, tr
        rb = np.stack([r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]], 1).astype(np.float64) * 0.5
        for i in range(len(g)):
            d = np.abs(rb - g[i][None]).max(1)
            k = int(np.argmin(d))
            if d[k] < 0.05:
                out[i] = int(r["track_id"][k])
        return out, tr


def row_data(raw, tid, tr_t, g, c, Ts, cap, vstat, rstat):
    N = len(g)
    kin = KIN[CLASSES[c]]
    AX, AY, GAM = kin["ax"], kin["ay"], kin["sr"]
    gcx = 0.5 * (g[:, 0] + g[:, 2]); gcy = 0.5 * (g[:, 1] + g[:, 3])
    glw = np.log(g[:, 2] - g[:, 0]); glh = np.log(g[:, 3] - g[:, 1])
    gl = np.stack([gcx, gcy, glw, glh], 1).tolist() if N else []
    res = {}
    for T in Ts:
        Tu = T * 1000
        base = [list(r) for r in gl]
        rc = [[0.0, 0.0] for _ in range(N)]; rs = [[0.0, 0.0] for _ in range(N)]; rsu = [[0.0, 0.0] for _ in range(N)]
        a1 = [[0.0] * 4 for _ in range(N)]; a2 = [[0.0] * 4 for _ in range(N)]
        br = [False] * N; kk = [-1] * N; slope = [[0.0, 0.0] for _ in range(N)]
        st = rstat.setdefault(T, dict(rows=0, rows_tid=0, anchor_rows=0, bracketed=0, inside_c=0, inside_joint_cap=0, inside_joint_nocap=0, size_rate_exceeds_gamma=0))
        st["rows"] += N
        for j in range(N):
            if tid[j] < 0 or tr_t is None:
                continue
            st["rows_tid"] += 1
            an = raw.anchors(int(tid[j]), Tu, AX, AY, vstat)
            if an is None:
                continue
            ks, ta, V, c2map, c2arr = an
            i = bisect.bisect_right(ta, tr_t) - 1
            if i < 0:
                continue
            if ta[i] == tr_t:
                st["anchor_rows"] += 1
                continue
            if i + 1 >= len(ks) or ks[i + 1] != ks[i] + 1:
                continue
            Dl = (ta[i + 1] - ta[i]) / 1e6; u = (tr_t - ta[i]) / 1e6; lam = u / Dl
            v0 = V[i]; v1 = V[i + 1]
            ch = [v0[q] + lam * (v1[q] - v0[q]) for q in range(4)]
            mw = abs(v1[2] - v0[2]) / Dl; mh = abs(v1[3] - v0[3]) / Dl
            st["size_rate_exceeds_gamma"] += int(mw > GAM or mh > GAM)
            rcx = 0.5 * AX * u * (Dl - u); rcy = 0.5 * AY * u * (Dl - u)
            tm = min(u, Dl - u)
            rwu = max(0.0, GAM - mw) * tm; rhu = max(0.0, GAM - mh) * tm
            rw, rh = (min(rwu, LCAP), min(rhu, LCAP)) if cap else (rwu, rhu)
            pr = c2arr[c2map[ks[i]]]
            al = []
            for ax in range(2):
                a, b, s1u, s2u, s1d, s2d, Aa = pr[ax]
                eu = a * u + Aa * (0.5 * u * u - (max(u - s1u, 0.0) ** 2 - max(u - s2u, 0.0) ** 2))
                ed = a * u - Aa * (0.5 * u * u - (max(u - s1d, 0.0) ** 2 - max(u - s2d, 0.0) ** 2))
                al += [0.5 * (eu + ed), 0.5 * (eu - ed)]
            assert abs(al[0]) + abs(al[1]) <= rcx * (1 + 1e-9) + TOL and abs(al[2]) + abs(al[3]) <= rcy * (1 + 1e-9) + TOL
            base[j] = ch; rc[j] = [rcx, rcy]; rs[j] = [rw, rh]; rsu[j] = [rwu, rhu]
            a1[j] = [0.0, rcx, 0.0, rcy]; a2[j] = al
            br[j] = True; kk[j] = ks[i]; slope[j] = [mw, mh]
            st["bracketed"] += 1
            ic = abs(gl[j][0] - ch[0]) <= rcx + 1e-9 and abs(gl[j][1] - ch[1]) <= rcy + 1e-9
            dw = abs(gl[j][2] - ch[2]); dh = abs(gl[j][3] - ch[3])
            st["inside_c"] += int(ic)
            st["inside_joint_cap"] += int(ic and dw <= min(rwu, LCAP) + 1e-9 and dh <= min(rhu, LCAP) + 1e-9)
            st["inside_joint_nocap"] += int(ic and dw <= rwu + 1e-9 and dh <= rhu + 1e-9)
        f = lambda x, s: np.array(x, np.float64).reshape(s)
        res[T] = dict(base=f(base, (N, 4)), rc=f(rc, (N, 2)), rs=f(rs, (N, 2)), rsu=f(rsu, (N, 2)), a1=f(a1, (N, 4)), a2=f(a2, (N, 4)),
                      br=np.array(br, bool), k=np.array(kk, np.int64), slope=f(slope, (N, 2)))
    return res


def load(root, raw_dir, n_clips, Ts, cap):
    stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, R.DIRS[MODELS[0]], "*.pkl")))
    assert len(stems) == 120
    sel = [stems[i] for i in np.linspace(0, 119, n_clips, dtype=int)] if n_clips < 120 else stems
    cells = []
    stats = dict(n_gt=0, n_gt_tid=0, max_dets_per_frame_class={m: 0 for m in MODELS}, max_dets_per_frame={m: 0 for m in MODELS}, frames_over_100={m: 0 for m in MODELS})
    vstat = dict(junctions=0, junctions_c1_both=0, junctions_axis=0, junctions_c1_axis=0, junctions_no_c1_exists_axis=0, intervals_axis_checked=0,
                 max_env_excess_px=-1e9, max_end_pos_err_px=0.0, max_end_vel_err=0.0, max_d2_over_A=0.0)
    rstat = {}
    for ri, s in enumerate(sel):
        raw = Raw(os.path.join(raw_dir, s + "_bbox.npy"))
        objs = {m: pickle.load(open(os.path.join(root, R.DIRS[m], s + ".pkl"), "rb")) for m in MODELS}
        n = min(len(o["gt"]) for o in objs.values())
        ft = np.full(n, np.nan)
        for fi in range(n):
            ts_seen = [int(src["t"][0]) for src in [objs[MODELS[0]]["gt"][fi]] + [objs[m]["pred"][fi] for m in MODELS] if len(src)]
            if ts_seen:
                assert len(set(ts_seen)) == 1, f"{s} frame {fi} timestamp mismatch: {ts_seen}"
                ft[fi] = float(ts_seen[0])
        ok = ~np.isnan(ft)
        ft = np.interp(np.arange(n), np.flatnonzero(ok), ft[ok])
        for fi in range(n):
            gb = R.filter_boxes_np(objs[MODELS[0]]["gt"][fi])
            dbs = {m: R.filter_boxes_np(objs[m]["pred"][fi]) for m in MODELS}
            for m in MODELS:
                stats["max_dets_per_frame"][m] = max(stats["max_dets_per_frame"][m], int(len(dbs[m])))
                stats["frames_over_100"][m] += int(len(dbs[m]) > 100)
            tau = float(ft[fi])
            for c in CLASSES:
                gc = gb[gb["class_id"] == c]
                g = np.stack([gc["x"], gc["y"], gc["x"] + gc["w"], gc["y"] + gc["h"]], 1).astype(np.float64) if len(gc) else np.zeros((0, 4))
                ps = {}
                for m in MODELS:
                    dc = dbs[m][dbs[m]["class_id"] == c]
                    stats["max_dets_per_frame_class"][m] = max(stats["max_dets_per_frame_class"][m], int(len(dc)))
                    if len(dc):
                        p = np.stack([dc["x"], dc["y"], dc["x"] + dc["w"], dc["y"] + dc["h"]], 1).astype(np.float64)
                        sc = dc["class_confidence"].astype(np.float64)
                        o = np.argsort(-sc, kind="mergesort")
                        ps[m] = (p[o], sc[o])
                    else:
                        ps[m] = (np.zeros((0, 4)), np.zeros(0))
                if len(g) == 0 and all(len(ps[m][0]) == 0 for m in MODELS):
                    continue
                if len(g):
                    tid, tr_t = raw.match(int(round(tau)), g, c)
                else:
                    tid, tr_t = np.zeros(0, np.int64), None
                stats["n_gt"] += len(g); stats["n_gt_tid"] += int((tid >= 0).sum())
                cell = dict(rec=ri, c=c, g=g, p=ps, tid=tid, d=row_data(raw, tid, tr_t, g, c, Ts, cap, vstat, rstat))
                cells.append(cell)
    return sel, cells, stats, vstat, rstat


def rows_boxes(D, idx, prm, cls):
    a = D["a1"] if cls == 1 else D["a2"]
    B = D["base"][idx]; A_ = a[idx]; S = D["rs"][idx]
    ex = (slice(None),) + (None,) * (prm.ndim - 2)
    cx = B[:, 0][ex] + A_[:, 0][ex] + A_[:, 1][ex] * prm[..., 0]
    cy = B[:, 1][ex] + A_[:, 2][ex] + A_[:, 3][ex] * prm[..., 1]
    w = np.exp(B[:, 2][ex] + S[:, 0][ex] * prm[..., 2])
    h = np.exp(B[:, 3][ex] + S[:, 1][ex] * prm[..., 3])
    return to_xyxy(cx, cy, w, h)


def bracket_args(D):
    B = D["base"]
    cxy = to_xyxy(B[:, 0], B[:, 1], np.exp(B[:, 2]), np.exp(B[:, 3]))
    G = len(B)
    return cxy, D["rc"][:, 0].reshape(1, G), D["rc"][:, 1].reshape(1, G), np.exp(-D["rs"][:, 0]).reshape(1, G), np.exp(D["rs"][:, 0]).reshape(1, G), np.exp(-D["rs"][:, 1]).reshape(1, G), np.exp(D["rs"][:, 1]).reshape(1, G)


def group_ids(T):
    keys = {}; gid = []
    for cell in CELLS:
        D = cell["d"][T]
        arr = np.full(len(cell["g"]), -1, np.int64)
        for j in np.flatnonzero(D["br"]):
            arr[j] = keys.setdefault((cell["rec"], cell["c"], int(cell["tid"][j]), int(D["k"][j])), len(keys))
        gid.append(arr)
    return gid, len(keys)


def fit_params(T, gid, NG, cls):
    fit = np.zeros((NG, len(MODELS), 4))
    best_b = np.full(NG, -1.0); where = np.full((NG, 2), -1, np.int64)
    for ci, cell in enumerate(CELLS):
        D = cell["d"][T]
        sc = D["rc"][:, 0] / np.exp(D["base"][:, 2]) + D["rc"][:, 1] / np.exp(D["base"][:, 3]) + D["rs"].sum(1)
        for j, g_ in enumerate(gid[ci]):
            if g_ >= 0 and sc[j] > best_b[g_]:
                best_b[g_] = sc[j]; where[g_] = (ci, j)
    by_cell = {}
    for g_, (ci, j) in enumerate(where):
        if ci >= 0:
            by_cell.setdefault(int(ci), []).append((g_, int(j)))
    for ci, lst in by_cell.items():
        cell = CELLS[ci]; D = cell["d"][T]
        cxy, rx, ry, swl, swh, shl, shh = bracket_args(D)
        a = D["a1"] if cls == 1 else D["a2"]
        for mi, m in enumerate(MODELS):
            p, s_ = cell["p"][m]
            if len(p) == 0:
                continue
            _, _, best, _ = may_must_wh(p, cxy, rx, ry, 0.5, swl, swh, shl, shh)
            for g_, gi in lst:
                ks = np.flatnonzero(best[:, gi] >= 0.5)
                if len(ks) == 0:
                    continue
                k = ks[np.argmax(s_[ks])]
                pcx = 0.5 * (p[k, 0] + p[k, 2]); pcy = 0.5 * (p[k, 1] + p[k, 3]); pw = p[k, 2] - p[k, 0]; ph = p[k, 3] - p[k, 1]
                B = D["base"][gi]; wx, wy = D["rc"][gi]; lw, lh = D["rs"][gi]
                dx = pcx - B[0]; dy = pcy - B[1]
                ox = np.sign(dx) * min(abs(dx), wx); oy = np.sign(dy) * min(abs(dy), wy)
                dxm = max(0.0, abs(dx) - wx); dym = max(0.0, abs(dy) - wy)
                cw, chh = math.exp(B[2]), math.exp(B[3])
                wl, wh_ = cw * math.exp(-lw), cw * math.exp(lw); hl, hh = chh * math.exp(-lh), chh * math.exp(lh)
                ws = np.clip([wl, wh_, pw, pw - 2 * dxm, pw + 2 * dxm], wl, wh_)
                hs = np.clip([hl, hh, ph, ph - 2 * dym, ph + 2 * dym], hl, hh)
                W, H = np.meshgrid(ws, hs)
                bx = to_xyxy(np.full(W.size, B[0] + ox), np.full(W.size, B[1] + oy), W.ravel(), H.ravel())
                b = int(np.argmax(iou_mat(p[k:k + 1], bx)[0]))
                qw = math.log(W.ravel()[b] / cw) / lw if lw > 0 else 0.0
                qh = math.log(H.ravel()[b] / chh) / lh if lh > 0 else 0.0
                sx = (ox - a[gi, 0]) / a[gi, 1] if abs(a[gi, 1]) > 1e-12 else 0.0
                sy = (oy - a[gi, 2]) / a[gi, 3] if abs(a[gi, 3]) > 1e-12 else 0.0
                fit[g_, mi] = (sx, sy, qw, qh)
    return np.clip(fit, -1.0, 1.0)


def cand_params(gids, fit):
    prm = np.zeros((len(gids), NC, 4))
    prm[:, :len(GRID)] = GRID[None]
    prm[:, len(GRID):] = fit[gids]
    return prm


def features(T, gid, NG, fit, cls):
    SA = {m: np.zeros((NG, NC), np.float32) for m in MODELS}
    NA = {m: np.zeros((NG, NC), np.int32) for m in MODELS}
    for ci, cell in enumerate(CELLS):
        ids = gid[ci]; sel = ids >= 0
        if not sel.any():
            continue
        D = cell["d"][T]
        cand = rows_boxes(D, np.flatnonzero(sel), cand_params(ids[sel], fit), cls)
        flat = cand.reshape(-1, 4); G = int(sel.sum())
        for m in MODELS:
            p, s_ = cell["p"][m]
            if len(p) == 0:
                continue
            iu = iou_mat(p, flat).reshape(len(p), G, NC)
            hit = iu[None] >= THR[:, None, None, None]
            conf = np.where(hit, s_[None, :, None, None], 0.0).max(1)
            np.add.at(SA[m], ids[sel], conf.sum(0).astype(np.float32))
            np.add.at(NA[m], ids[sel], (conf > 0).sum(0).astype(np.int32))
    return SA, NA


def witness_boxes(T, gid, fit, choice, cls, vw):
    out = []
    for ci, cell in enumerate(CELLS):
        ids = gid[ci]; g = cell["g"]
        if len(g) == 0:
            out.append(g); continue
        D = cell["d"][T]
        prm = np.zeros((len(g), 4)); sel = ids >= 0
        if sel.any():
            prm[sel] = cand_params(ids[sel], fit)[np.arange(sel.sum()), choice[ids[sel]]]
        vw["max_abs_param"] = max(vw["max_abs_param"], float(np.abs(prm).max()))
        x = rows_boxes(D, np.arange(len(g)), prm[:, None, :], cls)[:, 0]
        cx = 0.5 * (x[:, 0] + x[:, 2]); cy = 0.5 * (x[:, 1] + x[:, 3])
        lw = np.log(x[:, 2] - x[:, 0]); lh = np.log(x[:, 3] - x[:, 1])
        B = D["base"]
        ex = np.abs(cx - B[:, 0]) - D["rc"][:, 0]; ey = np.abs(cy - B[:, 1]) - D["rc"][:, 1]
        ew = np.abs(lw - B[:, 2]) - D["rs"][:, 0]; eh = np.abs(lh - B[:, 3]) - D["rs"][:, 1]
        assert ex.max() <= 1e-6 and ey.max() <= 1e-6 and ew.max() <= 1e-9 and eh.max() <= 1e-9
        vw["max_centre_excess_px"] = max(vw["max_centre_excess_px"], float(max(ex.max(), ey.max())))
        vw["max_logsize_excess"] = max(vw["max_logsize_excess"], float(max(ew.max(), eh.max())))
        fx = ~D["br"]
        if fx.any():
            assert np.allclose(x[fx], g[fx], atol=1e-6)
        if sel.any():
            k = np.flatnonzero(sel)
            Ax = np.array([KIN[CLASSES[cell["c"]]]["ax"], KIN[CLASSES[cell["c"]]]["ay"]])
            if cls == 1:
                vw["max_acc_over_A"] = max(vw["max_acc_over_A"], float(np.abs(prm[k, :2]).max()))
            gam = KIN[CLASSES[cell["c"]]]["sr"]
            sl = D["slope"][k]; okr = sl <= gam
            rate = sl + np.abs(prm[k, 2:]) * np.maximum(0.0, gam - sl)
            if okr.any():
                vw["max_logsize_rate_over_gamma"] = max(vw["max_logsize_rate_over_gamma"], float(rate[okr].max() / gam))
            vw["row_dims_anchor_rate_over_gamma"] += int((~okr).sum())
            vw["max_added_rate_where_anchor_rate_over_gamma"] = max(vw["max_added_rate_where_anchor_rate_over_gamma"], float((rate - sl)[~okr].max()) if (~okr).any() else 0.0)
            vw["perturbed_rows"] += int(len(k))
        vw["box_rows_checked"] += len(g)
        out.append(x)
    return out


def run_T(task):
    T, pairs, cls, marg = task
    t0 = time.time()
    gid, NG = group_ids(T)
    fit = fit_params(T, gid, NG, cls)
    SA, NA = features(T, gid, NG, fit, cls)
    vw = dict(max_abs_param=0.0, max_centre_excess_px=-1e9, max_logsize_excess=-1e9, max_acc_over_A=0.0, max_logsize_rate_over_gamma=0.0,
              row_dims_anchor_rate_over_gamma=0, max_added_rate_where_anchor_rate_over_gamma=0.0, perturbed_rows=0, box_rows_checked=0)
    res = []
    for A, B in pairs:
        best = None
        for st in STRATS:
            sa, sb, na, nb = SA[A], SA[B], NA[A], NA[B]
            if st == "dualconf":
                obj = sa - sb
            elif st == "hurtA":
                obj = sa - 1e-3 * sb
            elif st == "helpB":
                obj = 1e-3 * sa - sb
            else:
                obj = (na - nb).astype(np.float32) + 1e-3 * (sa - sb)
            choice = np.argmin(obj, axis=1) if NG else np.zeros(0, np.int64)
            bx = witness_boxes(T, gid, fit, choice, cls, vw)
            aa, bb = ap_of(A, bx), ap_of(B, bx)
            res.append([A, B, st, aa, bb, None, None])
            if best is None or aa - bb < best[0]:
                best = (aa - bb, len(res) - 1, bx)
        bx = best[2]
        res[best[1]][5] = ap_of(A, bx, True); res[best[1]][6] = ap_of(B, bx, True)
    return T, cls, res, dict(n_groups=NG, n_gt_bracketed=int(sum(int((x >= 0).sum()) for x in gid)), n_gt=int(sum(len(x) for x in gid)), witness=vw, wall_s=round(time.time() - t0, 1))


def marginal(task):
    T, m, c = task
    frames = []
    for cell in CELLS:
        if cell["c"] != c:
            continue
        p, s_ = cell["p"][m]
        if len(cell["g"]) == 0 and len(p) == 0:
            continue
        if len(cell["g"]) == 0:
            z = np.zeros((1, 0))
            frames.append((p, s_, cell["g"], z, z, z, z, z, z, cell["g"])); continue
        cxy, rx, ry, swl, swh, shl, shh = bracket_args(cell["d"][T])
        frames.append((p, s_, cxy, rx, ry, swl, swh, shl, shh, cell["g"]))
    return T, m, c, [marginal_ap(frames, thr) for thr in R.IOU_GRID]


def nominal(m):
    return m, ap_of(m, [c["g"] for c in CELLS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", dest="root", required=True, help="folder with one subfolder of <recording>.pkl prediction files per model")
    ap.add_argument("--data-root", dest="raw", required=True, help="folder with the raw 60 Hz <recording>_bbox.npy label files of the 1 Mpx test split")
    ap.add_argument("--env", required=True, help="validation-calibrated motion-envelope JSON with a kin_eval_grid block")
    ap.add_argument("--source", default="val")
    ap.add_argument("--q", default="p90")
    ap.add_argument("--n-clips", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ts", default="50,100,200,250,500")
    ap.add_argument("--classes", default="1,2")
    ap.add_argument("--nocap", action="store_true")
    ap.add_argument("--nchunk", type=int, default=0)
    ap.add_argument("--out", required=True, help="output JSON path")
    a = ap.parse_args()
    t0 = time.time()
    env = json.load(open(a.env))["kin_eval_grid"][a.q]
    for cn, d in env.items():
        e = d[a.source]
        KIN[cn] = dict(ax=e["A_x_eval_px_s2"], ay=e["A_y_eval_px_s2"], sr=e["gamma_per_s"])
    ts = [int(x) for x in a.ts.split(",")]
    clss = [int(x) for x in a.classes.split(",")]
    sel, cells, stats, vstat, rstat = load(a.root, a.raw, a.n_clips, ts, not a.nocap)
    CELLS.extend(cells)
    print("LOADED", len(sel), len(CELLS), json.dumps(stats), json.dumps(vstat), round(time.time() - t0, 1), flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(min(a.workers, len(MODELS))) as pool:
        for m, v in pool.map(nominal, MODELS):
            NOM[m] = v
    print("NOMINAL", json.dumps(NOM), round(time.time() - t0, 1), flush=True)
    pairs = []
    for i in range(len(MODELS)):
        for j in range(i + 1, len(MODELS)):
            mi, mj = MODELS[i], MODELS[j]
            pairs.append((mi, mj) if NOM[mi] >= NOM[mj] else (mj, mi))
    nh = len(ts) * len(clss)
    nchunk = a.nchunk if a.nchunk > 0 else (max(1, min(5, a.workers // nh)) if nh < a.workers else 1)
    heavy = [(T, pairs[i::nchunk], cl, None) for T in ts for cl in clss for i in range(nchunk)]
    pool = ctx.Pool(a.workers)
    hv = pool.map_async(run_T, heavy, chunksize=1)
    mg = pool.map_async(marginal, [(T, m, c) for T in ts for m in MODELS for c in CLASSES], chunksize=1)
    marg = mg.get()
    print("MARGINAL_DONE", round(time.time() - t0, 1), flush=True)
    hres = hv.get()
    pool.close(); pool.join()
    print("TRACK_DONE", round(time.time() - t0, 1), flush=True)
    acc = {}
    for T, m, c, r in marg:
        acc.setdefault((T, m), []).append(tuple(float(np.mean([x[k] for x in r])) for k in range(3)))
    M = {}
    for (T, m), lst in acc.items():
        assert len(lst) == len(CLASSES)
        v = [float(np.mean([x[k] for x in lst])) * 100.0 for k in range(3)]
        M.setdefault(T, {})[m] = dict(AP_lo=round(v[0], 3), AP_pt=round(v[1], 3), AP_hi=round(v[2], 3), nominal_inside=bool(v[0] - 1e-9 <= NOM[m] <= v[2] + 1e-9))
    out = {"0": dict(note="T=0: every box is an anchor label; bracket width 0", marginal_certified=sum(NOM[A] > NOM[B] for A, B in pairs), track_reversed=0, contradictions=0)}
    for cl in clss:
        W = {}; meta = {}
        for T, c_, rs, mt in hres:
            if c_ != cl:
                continue
            meta.setdefault(T, []).append(mt)
            for A, B, st, aa, bb, fa, fb in rs:
                W.setdefault(T, {}).setdefault((A, B), []).append((st, aa, bb, fa, fb))
        for T in ts:
            rows = []
            nviol = 0
            for A, B in pairs:
                x, y = M[T][A], M[T][B]
                cert = bool(x["AP_lo"] > y["AP_hi"])
                for st, aa, bb, _, _ in W[T][(A, B)]:
                    nviol += int(not (x["AP_lo"] - 1e-3 <= aa <= x["AP_hi"] + 1e-3)) + int(not (y["AP_lo"] - 1e-3 <= bb <= y["AP_hi"] + 1e-3))
                best = min(W[T][(A, B)], key=lambda z: z[1] - z[2])
                rows.append(dict(A_nominal_leader=A, B=B, nominal_gap=round(NOM[A] - NOM[B], 4), marginal_certified=cert,
                                 marginal_lower_gap=round(x["AP_lo"] - y["AP_hi"], 3), track_min_gap=round(best[1] - best[2], 4),
                                 track_best_strategy=best[0], AP_A_witness=round(best[1], 4), AP_B_witness=round(best[2], 4),
                                 reversed=bool(best[1] - best[2] <= 0),
                                 refiltered_AP_A=round(best[3], 4), refiltered_AP_B=round(best[4], 4), refiltered_reversed=bool(best[3] - best[4] <= 0),
                                 all_strategies=[(s, round(p, 4), round(q, 4)) for s, p, q, _, _ in W[T][(A, B)]]))
            key = str(T)
            out.setdefault(key, {})["class%d" % cl] = dict(
                marginal_certified=sum(r["marginal_certified"] for r in rows), track_reversed=sum(r["reversed"] for r in rows),
                standing_unresolved=sum((not r["marginal_certified"]) and (not r["reversed"]) for r in rows),
                contradictions=sum(r["marginal_certified"] and r["reversed"] for r in rows),
                refiltered_reversed=sum(r["refiltered_reversed"] for r in rows),
                reversal_changes_under_refilter=sum(r["reversed"] != r["refiltered_reversed"] for r in rows),
                witness_AP_outside_marginal_bracket=nviol, verification=meta[T], pairs=rows)
            out[key]["marginal_models"] = M[T]
            assert out[key]["class%d" % cl]["contradictions"] == 0
    res = dict(n_clips=len(sel), stems=sel, load_stats=stats, class2_profile_checks=vstat, row_stats={str(k): v for k, v in rstat.items()}, kin=KIN, kin_source=a.source,
               quantile=a.q, size_cap=None if a.nocap else "ln 1.4", nominal_frame_index_AP=NOM, anchor_rule="anchor at kT = the track's own raw 60 Hz label nearest kT, |t_m - kT| <= 8.5 ms; Delta = t_{m+1} - t_m",
               results=out, wall_s=round(time.time() - t0, 1))
    json.dump(res, open(a.out, "w"), indent=1)
    print("SUMMARY", json.dumps({T: {k: (v[k]["marginal_certified"], v[k]["track_reversed"], v[k]["standing_unresolved"], v[k]["contradictions"], v[k]["refiltered_reversed"]) for k in v if k.startswith("class")} for T, v in out.items() if T != "0"}), flush=True)


if __name__ == "__main__":
    main()
