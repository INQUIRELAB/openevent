#!/usr/bin/env python3
"""Exact 5-knot Manski bracket evaluator for sparse-label detector rankings (Supplementary Note 7).

may/must IoU bounds use five width knots and five height knots, which is exact over the admissible
size rectangle; self_test_exact5() checks this against a dense 2D search. Prediction pickles are read
from --pred-dir/<model>/<recording>.pkl.
"""
import argparse, glob, json, math, multiprocessing as mp, os, pathlib, pickle, time
import numpy as np

MODELS = ["rvt-t-1mpx", "rvt-s-1mpx", "rvt-b-1mpx", "s5vit-s-1mpx-v2", "s5vit-b-1mpx-v2", "leod-rvt-s-1mpx-v2"]
DIRS = {m: m for m in MODELS}
CLASSES = {0: "pedestrian", 1: "two-wheeler", 2: "car"}
IOU_GRID = [round(0.50 + 0.05 * i, 2) for i in range(10)]
CADENCES = [0, 50, 100, 200, 250, 500]
G_DATA = {}


def coco_ap_from_hits(hits_prefix, n_gt):
    if n_gt <= 0 or len(hits_prefix) == 0:
        return 0.0
    K = len(hits_prefix)
    k_idx = np.arange(1, K + 1, dtype=np.float64)
    prec = np.asarray(hits_prefix, dtype=np.float64) / (k_idx + np.spacing(1.0))
    rec = np.asarray(hits_prefix, dtype=np.float64) / float(n_gt)
    pr_env = np.maximum.accumulate(prec[::-1])[::-1]
    rec_thrs = np.linspace(0.0, 1.0, 101, endpoint=True)
    inds = np.searchsorted(rec, rec_thrs, side="left")
    q = np.zeros(101, dtype=np.float64)
    valid = inds < K
    q[valid] = pr_env[inds[valid]]
    return float(np.mean(q))


def frame_may_must_exact5(preds_xyxy, gts_xyxy, rx, ry, iou_thr=0.50, s_lo=1.0, s_hi=1.0):
    """EXACT best-case ('may', 5-knot piecewise-linear fractional max) and worst-case ('must', 4-corner minimum; Supplementary Note 7).

    For fixed (pw, ph, dx_min, dy_min) and gw in [w_lo, w_hi], gh in [h_lo, h_hi]:
      ix(gw) = max(0, min(pw, gw, 0.5*(pw + gw) - dx_min))
    is piecewise linear with breakpoints ONLY at gw in {pw - 2*dx_min, pw, pw + 2*dx_min}.
    On each interval between breakpoints, IoU(gw) = (a*gw + b)/(c*gw + d) is monotone in gw,
    so the exact global maximum over [w_lo, w_hi] x [h_lo, h_hi] MUST be attained at one of the
    5x5 = 25 exact knot pairs! (Handles both scalar and per-GT-box array rx, ry, s_lo, s_hi.)
    """
    K = len(preds_xyxy)
    G = len(gts_xyxy)
    if K == 0 or G == 0:
        z = np.zeros((K, G), dtype=np.float64)
        return [[] for _ in range(K)], [[] for _ in range(K)], z, z, z

    px1, py1, px2, py2 = preds_xyxy[:, 0:1], preds_xyxy[:, 1:2], preds_xyxy[:, 2:3], preds_xyxy[:, 3:4]
    pw = np.maximum(0.0, px2 - px1)
    ph = np.maximum(0.0, py2 - py1)
    pcx = 0.5 * (px1 + px2)
    pcy = 0.5 * (py1 + py2)

    gx1, gy1, gx2, gy2 = gts_xyxy[None, :, 0], gts_xyxy[None, :, 1], gts_xyxy[None, :, 2], gts_xyxy[None, :, 3]
    gw0 = np.maximum(1e-6, gx2 - gx1)
    gh0 = np.maximum(1e-6, gy2 - gy1)
    gcx = 0.5 * (gx1 + gx2)
    gcy = 0.5 * (gy1 + gy2)

    dx = np.abs(pcx - gcx)
    dy = np.abs(pcy - gcy)

    ix0 = np.maximum(0.0, np.minimum(pw, gw0) - np.maximum(0.0, dx - 0.5 * np.abs(pw - gw0)))
    iy0 = np.maximum(0.0, np.minimum(ph, gh0) - np.maximum(0.0, dy - 0.5 * np.abs(ph - gh0)))
    inter0 = ix0 * iy0
    iou0 = inter0 / np.maximum(1e-9, pw * ph + gw0 * gh0 - inter0)

    dx_min = np.maximum(0.0, dx - rx)
    dy_min = np.maximum(0.0, dy - ry)
    dx_max = dx + rx
    dy_max = dy + ry

    w_lo = gw0 * s_lo
    w_hi = gw0 * s_hi
    h_lo = gh0 * s_lo
    h_hi = gh0 * s_hi

    has_scale = np.any(s_hi > s_lo + 1e-9)
    if has_scale:
        w_cands = (
            w_lo,
            w_hi,
            np.clip(pw, w_lo, w_hi),
            np.clip(pw - 2.0 * dx_min, w_lo, w_hi),
            np.clip(pw + 2.0 * dx_min, w_lo, w_hi),
        )
        h_cands = (
            h_lo,
            h_hi,
            np.clip(ph, h_lo, h_hi),
            np.clip(ph - 2.0 * dy_min, h_lo, h_hi),
            np.clip(ph + 2.0 * dy_min, h_lo, h_hi),
        )
    else:
        w_cands = (gw0,)
        h_cands = (gh0,)

    best_iou = np.zeros((K, G), dtype=np.float64)
    for gw in w_cands:
        ix = np.maximum(0.0, np.minimum(np.minimum(pw, gw), 0.5 * (pw + gw) - dx_min))
        for gh in h_cands:
            iy = np.maximum(0.0, np.minimum(np.minimum(ph, gh), 0.5 * (ph + gh) - dy_min))
            inter = ix * iy
            iou = inter / np.maximum(1e-9, pw * ph + gw * gh - inter)
            best_iou = np.maximum(best_iou, iou)

    w_crn = (w_lo, w_hi) if has_scale else (gw0,)
    h_crn = (h_lo, h_hi) if has_scale else (gh0,)
    worst_iou = np.ones((K, G), dtype=np.float64)
    for gw in w_crn:
        ix = np.maximum(0.0, np.minimum(np.minimum(pw, gw), 0.5 * (pw + gw) - dx_max))
        for gh in h_crn:
            iy = np.maximum(0.0, np.minimum(np.minimum(ph, gh), 0.5 * (ph + gh) - dy_max))
            inter = ix * iy
            iou = inter / np.maximum(1e-9, pw * ph + gw * gh - inter)
            worst_iou = np.minimum(worst_iou, iou)

    may_adj = [np.flatnonzero(best_iou[i] >= iou_thr).tolist() for i in range(K)]
    must_adj = [np.flatnonzero(worst_iou[i] >= iou_thr).tolist() for i in range(K)]
    return may_adj, must_adj, iou0, best_iou, worst_iou


def self_test_exact5():
    """Verify exact 5-knot optimality against a dense 2D search."""
    rng = np.random.default_rng(20261125)
    max_under = 0.0
    worst_missed_by_3knot = 0.0
    for _ in range(500):
        pw = rng.uniform(10, 120)
        ph = rng.uniform(10, 120)
        gw0 = rng.uniform(10, 120)
        gh0 = rng.uniform(10, 120)
        dx = rng.uniform(0, 30)
        dy = rng.uniform(0, 30)
        rx = rng.uniform(0, 10)
        ry = rng.uniform(0, 10)
        s_hi = rng.uniform(1.01, 1.40)
        s_lo = 1.0 / s_hi
        pxy = np.array([[0.0, 0.0, pw, ph]])
        gxy = np.array([[dx + 0.5 * (pw - gw0), dy + 0.5 * (ph - gh0),
                         dx + 0.5 * (pw + gw0), dy + 0.5 * (ph + gh0)]])
        _, _, _, best5, _ = frame_may_must_exact5(pxy, gxy, rx, ry, 0.5, s_lo, s_hi)
        # 3-knot baseline for comparison
        w3 = [gw0 * s_lo, gw0 * s_hi, np.clip(pw, gw0 * s_lo, gw0 * s_hi)]
        h3 = [gh0 * s_lo, gh0 * s_hi, np.clip(ph, gh0 * s_lo, gh0 * s_hi)]
        dxm, dym = max(0.0, dx - rx), max(0.0, dy - ry)
        b3 = 0.0
        for gw in w3:
            ix = max(0.0, min(pw, gw, 0.5 * (pw + gw) - dxm))
            for gh in h3:
                iy = max(0.0, min(ph, gh, 0.5 * (ph + gh) - dym))
                b3 = max(b3, (ix * iy) / max(1e-9, pw * ph + gw * gh - ix * iy))
        # Fine 2D grid + exact knots
        ws = np.linspace(gw0 * s_lo, gw0 * s_hi, 81)
        hs = np.linspace(gh0 * s_lo, gh0 * s_hi, 81)
        W, H = np.meshgrid(ws, hs)
        IX = np.maximum(0.0, np.minimum(np.minimum(pw, W), 0.5 * (pw + W) - dxm))
        IY = np.maximum(0.0, np.minimum(np.minimum(ph, H), 0.5 * (ph + H) - dym))
        bg = float(np.max((IX * IY) / np.maximum(1e-9, pw * ph + W * H - IX * IY)))
        max_under = max(max_under, bg - float(best5[0, 0]))
        worst_missed_by_3knot = max(worst_missed_by_3knot, float(best5[0, 0]) - b3)
    assert max_under <= 1e-12, f"5-knot underestimated grid by {max_under}"
    return {"n_random_cases": 500, "max_grid_underestimation": max_under,
            "max_gap_3knot_vs_5knot": round(worst_missed_by_3knot, 6), "pass": True}


def eval_dataset_manski_exact5(frames_data, rx, ry, iou_thr=0.50, s_lo=1.0, s_hi=1.0, per_frame_params=False):
    n_gt_tot = 0
    per_img = []
    global_events = []

    for img_idx, item in enumerate(frames_data):
        if per_frame_params:
            preds_xyxy, scores, gts_xyxy, f_rx, f_ry, f_slo, f_shi, gt_true_xyxy = item
        else:
            preds_xyxy, scores, gts_xyxy = item
            f_rx, f_ry, f_slo, f_shi, gt_true_xyxy = rx, ry, s_lo, s_hi, gts_xyxy
        G = len(gts_xyxy)
        n_gt_tot += G
        K = len(preds_xyxy)
        if K == 0:
            per_img.append(None)
            continue
        order = np.argsort(-scores, kind="mergesort")
        pxy = preds_xyxy[order]
        sc = scores[order]
        may_adj, must_adj, iou_anchor, _, _ = frame_may_must_exact5(pxy, gts_xyxy, f_rx, f_ry, iou_thr=iou_thr, s_lo=f_slo, s_hi=f_shi)
        if gt_true_xyxy is not None and len(gt_true_xyxy) == G:
            _, _, iou_true, _, _ = frame_may_must_exact5(pxy, gt_true_xyxy, 0.0, 0.0, iou_thr=iou_thr, s_lo=1.0, s_hi=1.0)
        else:
            iou_true = iou_anchor

        du = np.zeros(K, dtype=np.int8)
        dl = np.zeros(K, dtype=np.int8)
        dh = np.zeros(K, dtype=np.int8)

        if G > 0:
            match_gt = [-1] * G
            def try_aug(u, seen):
                for g in may_adj[u]:
                    if seen[g]:
                        continue
                    seen[g] = True
                    if match_gt[g] == -1 or try_aug(match_gt[g], seen):
                        match_gt[g] = u
                        return True
                return False

            guaranteed = set()
            matched0 = [False] * G
            for lk in range(K):
                seen = [False] * G
                if try_aug(lk, seen):
                    du[lk] = 1
                if len(may_adj[lk]) == 1 and len(must_adj[lk]) == 1 and may_adj[lk][0] == must_adj[lk][0]:
                    g = must_adj[lk][0]
                    if g not in guaranteed:
                        guaranteed.add(g)
                        dl[lk] = 1
                best_j = -1
                best_v = iou_thr - 1e-12
                row = iou_true[lk]
                for g in range(G):
                    if not matched0[g] and row[g] >= iou_thr and row[g] > best_v:
                        best_v = float(row[g])
                        best_j = g
                if best_j >= 0:
                    matched0[best_j] = True
                    dh[lk] = 1

        per_img.append((du, dl, dh))
        for lk in range(K):
            global_events.append((float(sc[lk]), img_idx, lk))

    if n_gt_tot == 0 or not global_events:
        return 0.0, 0.0, 0.0, n_gt_tot

    global_events.sort(key=lambda x: -x[0])
    M = len(global_events)
    du_g = np.empty(M, dtype=np.int64)
    dl_g = np.empty(M, dtype=np.int64)
    dh_g = np.empty(M, dtype=np.int64)
    for idx, (_, img_idx, lk) in enumerate(global_events):
        du, dl, dh = per_img[img_idx]
        du_g[idx] = du[lk]
        dl_g[idx] = dl[lk]
        dh_g[idx] = dh[lk]

    u_pref = np.cumsum(du_g)
    l_pref = np.minimum(u_pref, np.cumsum(dl_g))
    h_pref = np.cumsum(dh_g)
    return coco_ap_from_hits(l_pref, n_gt_tot), coco_ap_from_hits(h_pref, n_gt_tot), coco_ap_from_hits(u_pref, n_gt_tot), n_gt_tot


def filter_boxes_np(arr, min_t=500000, min_diag=30.0, min_side=10.0):
    if len(arr) == 0:
        return arr
    w = arr["w"].astype(np.float64)
    h = arr["h"].astype(np.float64)
    diag = np.sqrt(w * w + h * h)
    m = (arr["t"] >= min_t) & (diag >= min_diag) & (w >= min_side) & (h >= min_side)
    return arr[m]


def kin_for(env, q, ref=None):
    kin = {}
    for cn in CLASSES.values():
        e = (ref or env)[cn] if ref is None else ref["class_operating_envelope"][cn]
        kin[cn] = dict(
            ax=round(0.5 * float(e["ax_px_s2"][f"p{q}"]), 2),
            ay=round(0.5 * float(e["ay_px_s2"][f"p{q}"]), 2),
            sr=round(max(float(e["gamma_x_per_s"][f"p{q}"]), float(e["gamma_y_per_s"][f"p{q}"])), 3),
        )
    return kin


def task_proto_a(t):
    q, m, dt_ms, kin = t
    dt_s = dt_ms / 1000.0
    aap = []
    for c, cn in CLASSES.items():
        rx = 0.125 * kin[cn]["ax"] * (dt_s ** 2)
        ry = 0.125 * kin[cn]["ay"] * (dt_s ** 2)
        s_hi = min(1.4, math.exp(0.5 * kin[cn]["sr"] * 0.5 * dt_s)) if dt_ms > 0 else 1.0
        s_lo = 1.0 / s_hi
        r = [eval_dataset_manski_exact5(G_DATA["a"][m][c], rx, ry, iou_thr=thr, s_lo=s_lo, s_hi=s_hi)[:3] for thr in IOU_GRID]
        aap.append(tuple(float(np.mean([x[k] for x in r])) for k in range(3)))
    mA = [float(np.mean([x[k] for x in aap])) * 100.0 for k in range(3)]
    return q, m, dt_ms, dict(AP_lo=round(mA[0], 3), AP_pt=round(mA[1], 3), AP_hi=round(mA[2], 3), width_AP=round(mA[2] - mA[0], 3))


def task_proto_b(t):
    q, m, step, kin = t
    aap = []
    for c, cn in CLASSES.items():
        frames = []
        for pxy, sc, anc_mid, dt_s_arr, gt_true in G_DATA["b"][step][m][c]:
            rx = 0.125 * kin[cn]["ax"] * (dt_s_arr ** 2)
            ry = 0.125 * kin[cn]["ay"] * (dt_s_arr ** 2)
            s_hi = np.minimum(1.4, np.exp(0.25 * kin[cn]["sr"] * dt_s_arr))
            s_lo = 1.0 / s_hi
            frames.append((pxy, sc, anc_mid, rx[None, :], ry[None, :], s_lo[None, :], s_hi[None, :], gt_true))
        r = [eval_dataset_manski_exact5(frames, 0.0, 0.0, iou_thr=thr, per_frame_params=True)[:3] for thr in IOU_GRID]
        aap.append(tuple(float(np.mean([x[k] for x in r])) for k in range(3)))
    mA = [float(np.mean([x[k] for x in aap])) * 100.0 for k in range(3)]
    return q, m, step, dict(AP_lo=round(mA[0], 3), AP_pt=round(mA[1], 3), AP_hi=round(mA[2], 3), width_AP=round(mA[2] - mA[0], 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--pred-dir", dest="root", help="folder with one subfolder of <recording>.pkl prediction files per model")
    ap.add_argument("--env", help="motion-envelope JSON (per-class quantiles)")
    ap.add_argument("--ref-env")
    ap.add_argument("--pcts", default="75,80,85,90,95")
    ap.add_argument("--n-clips", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", help="output JSON path")
    a = ap.parse_args()

    st = self_test_exact5()
    print("SELF_TEST:", json.dumps(st), flush=True)
    if a.self_test_only:
        return

    t0 = time.time()
    stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.root, DIRS[MODELS[0]], "*.pkl")))
    assert len(stems) == 120
    idx = np.linspace(0, len(stems) - 1, a.n_clips, dtype=int)
    sel = [stems[i] for i in idx]

    data_a = {m: {c: [] for c in CLASSES} for m in MODELS}
    anchor_steps = [1, 2, 3]  # flanking fi-k, fi+k -> ~200, 400, 600 ms on 10Hz / ~100, 200, 300 ms on 20Hz
    data_b = {k: {m: {c: [] for c in CLASSES} for m in MODELS} for k in anchor_steps}
    b_stats = {k: {"n_frames": 0, "n_matched_tracks": 0, "n_total_true_gt": 0, "dt_ms_list": [], "contained_p90": 0} for k in anchor_steps}

    env = json.load(open(a.env))["classes"]
    ref_env = json.load(open(a.ref_env)) if a.ref_env else None
    pcts = [int(x) for x in a.pcts.split(",")]
    kins = {q: (kin_for(None, 90, ref_env) if (q == 90 and ref_env is not None) else kin_for(env, q)) for q in pcts}

    for s in sel:
        objs = {m: pickle.load(open(os.path.join(a.root, DIRS[m], s + ".pkl"), "rb")) for m in MODELS}
        n = min(len(o["gt"]) for o in objs.values())
        g_list = [filter_boxes_np(objs[MODELS[0]]["gt"][fi], 500000, 30.0, 10.0) for fi in range(n)]
        # Protocol A
        for fi in range(n):
            gb = g_list[fi]
            for m in MODELS:
                db = filter_boxes_np(objs[m]["pred"][fi], 500000, 30.0, 10.0)
                for c in CLASSES:
                    gc = gb[gb["class_id"] == c]
                    dc = db[db["class_id"] == c]
                    if len(gc) == 0 and len(dc) == 0:
                        continue
                    g = np.stack([gc["x"], gc["y"], gc["x"] + gc["w"], gc["y"] + gc["h"]], 1).astype(np.float64) if len(gc) else np.zeros((0, 4))
                    p = np.stack([dc["x"], dc["y"], dc["x"] + dc["w"], dc["y"] + dc["h"]], 1).astype(np.float64) if len(dc) else np.zeros((0, 4))
                    sc = dc["class_confidence"].astype(np.float64) if len(dc) else np.zeros((0,))
                    data_a[m][c].append((p, sc, g))
        # Protocol B: true flanking-anchor midpoint interpolation (matched by track_id between fi-k and fi+k)
        for k in anchor_steps:
            for fi in range(k, n - k):
                gl, gm, gr = g_list[fi - k], g_list[fi], g_list[fi + k]
                if len(gl) == 0 or len(gr) == 0 or len(gm) == 0:
                    continue
                tl = float(gl["t"][0]); tm = float(gm["t"][0]); tr = float(gr["t"][0])
                if not (tl < tm < tr):
                    continue
                dt_s = (tr - tl) / 1e6
                if dt_s <= 0.01 or dt_s > 1.5:
                    continue
                alpha = (tm - tl) / (tr - tl)
                b_stats[k]["n_frames"] += 1
                b_stats[k]["dt_ms_list"].append(dt_s * 1000.0)
                # Build lookup (class_id, track_id) -> box
                l_map = {(int(b["class_id"]), int(b["track_id"])): b for b in gl}
                r_map = {(int(b["class_id"]), int(b["track_id"])): b for b in gr}
                m_map = {(int(b["class_id"]), int(b["track_id"])): b for b in gm}
                b_stats[k]["n_total_true_gt"] += len(gm)
                per_c_anc = {}
                for c, cn in CLASSES.items():
                    anc_rows, dt_rows, true_rows = [], [], []
                    for (cid, tid), bl in l_map.items():
                        if cid != c or (cid, tid) not in r_map:
                            continue
                        br = r_map[(cid, tid)]
                        # Linearly interpolate center at alpha, geometric interpolate size
                        cxl = float(bl["x"]) + 0.5 * float(bl["w"]); cyl = float(bl["y"]) + 0.5 * float(bl["h"])
                        cxr = float(br["x"]) + 0.5 * float(br["w"]); cyr = float(br["y"]) + 0.5 * float(br["h"])
                        cxm = (1.0 - alpha) * cxl + alpha * cxr
                        cym = (1.0 - alpha) * cyl + alpha * cyr
                        wm = (float(bl["w"]) ** (1.0 - alpha)) * (float(br["w"]) ** alpha)
                        hm = (float(bl["h"]) ** (1.0 - alpha)) * (float(br["h"]) ** alpha)
                        anc_rows.append([cxm - 0.5 * wm, cym - 0.5 * hm, cxm + 0.5 * wm, cym + 0.5 * hm])
                        dt_rows.append(dt_s)
                        if (cid, tid) in m_map:
                            bt = m_map[(cid, tid)]
                            true_rows.append([float(bt["x"]), float(bt["y"]), float(bt["x"]) + float(bt["w"]), float(bt["y"]) + float(bt["h"])])
                            b_stats[k]["n_matched_tracks"] += 1
                            # Check p90 containment
                            t_cx = float(bt["x"]) + 0.5 * float(bt["w"]); t_cy = float(bt["y"]) + 0.5 * float(bt["h"])
                            rx90 = 0.5 * kins[90][cn]["ax"] * (tm - tl) * (tr - tm) / 1e12
                            ry90 = 0.5 * kins[90][cn]["ay"] * (tm - tl) * (tr - tm) / 1e12
                            shi90 = min(1.4, math.exp(kins[90][cn]["sr"] * min(tm - tl, tr - tm) / 2e6))
                            if abs(t_cx - cxm) <= rx90 and abs(t_cy - cym) <= ry90 and (wm / shi90 <= float(bt["w"]) <= wm * shi90) and (hm / shi90 <= float(bt["h"]) <= hm * shi90):
                                b_stats[k]["contained_p90"] += 1
                        else:
                            true_rows.append(anc_rows[-1])
                    per_c_anc[c] = (
                        np.asarray(anc_rows, dtype=np.float64) if anc_rows else np.zeros((0, 4)),
                        np.asarray(dt_rows, dtype=np.float64) if dt_rows else np.zeros((0,)),
                        np.asarray(true_rows, dtype=np.float64) if true_rows else np.zeros((0, 4)),
                    )
                for m in MODELS:
                    db = filter_boxes_np(objs[m]["pred"][fi], 500000, 30.0, 10.0)
                    for c in CLASSES:
                        anc_g, dt_a, true_g = per_c_anc[c]
                        dc = db[db["class_id"] == c]
                        if len(anc_g) == 0 and len(dc) == 0:
                            continue
                        p = np.stack([dc["x"], dc["y"], dc["x"] + dc["w"], dc["y"] + dc["h"]], 1).astype(np.float64) if len(dc) else np.zeros((0, 4))
                        sc = dc["class_confidence"].astype(np.float64) if len(dc) else np.zeros((0,))
                        data_b[k][m][c].append((p, sc, anc_g, dt_a, true_g))

    G_DATA["a"] = data_a
    G_DATA["b"] = data_b

    jobs_a = [(0, m, 0, kins[pcts[0]]) for m in MODELS]
    jobs_a += [(q, m, dt, kins[q]) for q in pcts for m in MODELS for dt in CADENCES if dt > 0]
    jobs_b = [(q, m, k, kins[q]) for q in pcts for m in MODELS for k in anchor_steps]

    with mp.get_context("fork").Pool(a.workers) as pool:
        res_a = pool.map(task_proto_a, jobs_a, chunksize=1)
        res_b = pool.map(task_proto_b, jobs_b, chunksize=1)

    base_a = {m: r for q, m, dt, r in res_a if dt == 0}
    per_a = {}
    for q, m, dt, r in res_a:
        if dt > 0:
            per_a.setdefault(q, {}).setdefault(dt, {})[m] = r
    per_b = {}
    for q, m, k, r in res_b:
        per_b.setdefault(q, {}).setdefault(k, {})[m] = r

    def summarize_pairs(pm):
        cert = 0
        for i in range(len(MODELS)):
            for j in range(i + 1, len(MODELS)):
                x, y = pm[MODELS[i]], pm[MODELS[j]]
                cert += int((x["AP_lo"] > y["AP_hi"]) or (y["AP_lo"] > x["AP_hi"]))
        return dict(
            certified_pairs=cert, total_pairs=15,
            mean_width_AP=round(float(np.mean([pm[m]["width_AP"] for m in MODELS])), 3),
            models=pm,
        )

    out_a = {f"p{q}": {str(dt): summarize_pairs(base_a if dt == 0 else per_a[q][dt]) for dt in CADENCES} for q in pcts}
    out_b = {f"p{q}": {f"step_{k}": summarize_pairs(per_b[q][k]) for k in anchor_steps} for q in pcts}
    b_meta = {
        f"step_{k}": dict(
            n_frames=v["n_frames"],
            n_matched_tracks=v["n_matched_tracks"],
            n_total_true_gt=v["n_total_true_gt"],
            track_match_frac=round(v["n_matched_tracks"] / max(1, v["n_total_true_gt"]), 4),
            p90_empirical_containment=round(v["contained_p90"] / max(1, v["n_matched_tracks"]), 4),
            dt_ms_p50=round(float(np.median(v["dt_ms_list"])), 2) if v["dt_ms_list"] else None,
            dt_ms_mean=round(float(np.mean(v["dt_ms_list"])), 2) if v["dt_ms_list"] else None,
        ) for k, v in b_stats.items()
    }
    res = dict(
        self_test=st,
        n_clips=len(sel),
        protocol_a_exact5_perturbation=out_a,
        protocol_b_true_flanking_anchor=out_b,
        protocol_b_anchor_meta=b_meta,
        wall_s=round(time.time() - t0, 1),
    )
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=2))
    print("PROTO_A_EXACT5:", json.dumps({p: {dt: (v["certified_pairs"], v["mean_width_AP"]) for dt, v in c.items()} for p, c in out_a.items()}), flush=True)
    print("PROTO_B_ANCHOR:", json.dumps({p: {k: (v["certified_pairs"], v["mean_width_AP"]) for k, v in c.items()} for p, c in out_b.items()}), flush=True)
    print("PROTO_B_META:", json.dumps(b_meta), flush=True)


if __name__ == "__main__":
    main()
