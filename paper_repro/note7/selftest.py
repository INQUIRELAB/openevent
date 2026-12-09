import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chord_manski as C  # noqa: E402
import run_manski_exact as R  # noqa: E402


def main():
    out = {"exact5": R.self_test_exact5()}

    g = np.array([[10.0, 10.0, 50.0, 40.0], [100.0, 100.0, 160.0, 150.0]])
    p = np.array([[10.0, 10.0, 50.0, 40.0], [101.0, 99.0, 159.0, 151.0], [300.0, 300.0, 320.0, 330.0]])
    iou = C.iou_mat(p, g)
    assert abs(iou[0, 0] - 1.0) < 1e-12 and iou[2].max() == 0.0
    hits = C.greedy_hits(iou)
    assert hits[0].all() and not hits[2].any()

    may, must, best, worst = C.may_must_wh(p[:1], g[:1], 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0)
    assert may == [[0]] and must == [[0]] and abs(best[0, 0] - 1.0) < 1e-12 and abs(worst[0, 0] - 1.0) < 1e-12
    may, must, best, worst = C.may_must_wh(p[1:2], g[1:2], 6.0, 6.0, 0.5, 1 / 1.2, 1.2, 1 / 1.2, 1.2)
    assert best[0, 0] >= iou[1, 1] - 1e-12 >= worst[0, 0] - 1e-12

    rng = np.random.default_rng(7)
    frames = []
    for _ in range(4):
        gt = np.array([[20.0, 20.0, 80.0, 70.0], [200.0, 50.0, 260.0, 120.0]])
        pr = gt + rng.normal(0, 3, gt.shape)
        cx = 0.5 * (gt[:, 0] + gt[:, 2]); cy = 0.5 * (gt[:, 1] + gt[:, 3])
        w = gt[:, 2] - gt[:, 0]; h = gt[:, 3] - gt[:, 1]
        cxy = C.to_xyxy(cx, cy, w, h)
        rx = np.full((1, 2), 4.0); ry = np.full((1, 2), 4.0)
        lo = np.full((1, 2), 1 / 1.1); hi = np.full((1, 2), 1.1)
        frames.append((pr, rng.uniform(0.3, 1.0, len(pr)), cxy, rx, ry, lo, hi, lo, hi, gt))
    for thr in (0.5, 0.75, 0.9):
        a_lo, a_pt, a_hi = C.marginal_ap(frames, thr)
        assert 0.0 <= a_lo and a_lo <= a_pt + 1e-12 and a_pt <= a_hi + 1e-12 and a_hi <= 1.0 + 1e-12, (a_lo, a_pt, a_hi)
        out[f"marginal_ap_iou{thr}"] = [round(a_lo, 6), round(a_pt, 6), round(a_hi, 6)]

    vstat = dict(junctions=0, junctions_c1_both=0, junctions_axis=0, junctions_c1_axis=0, junctions_no_c1_exists_axis=0,
                 intervals_axis_checked=0, max_env_excess_px=-1e9, max_end_pos_err_px=0.0, max_end_vel_err=0.0, max_d2_over_A=0.0)
    ks = np.arange(6, dtype=np.int64)
    ta = ks * 100000 + np.array([0, 3000, -2000, 4000, 0, -5000])
    tt = ta / 1e6
    V = np.stack([50 + 40 * tt + 30 * tt ** 2, 80 - 20 * tt + 10 * np.sin(3 * tt), np.zeros_like(tt), np.zeros_like(tt)], 1)
    m, arr = C.c2_track(ks, ta, V, 200.0, 150.0, vstat)
    assert len(m) == 5 and arr is not None
    assert vstat["max_d2_over_A"] <= 1.0 + 1e-6, vstat
    assert vstat["max_end_pos_err_px"] <= 1e-9 and vstat["max_end_vel_err"] <= 1e-9 and vstat["max_env_excess_px"] <= 1e-9, vstat
    out["class2_profiles"] = {k: vstat[k] for k in ("junctions", "junctions_c1_both", "intervals_axis_checked", "max_d2_over_A",
                                                     "max_end_pos_err_px", "max_end_vel_err", "max_env_excess_px")}
    out["pass"] = True
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
