"""Pooled COCO AP evaluator supporting capture-level paired bootstrap resampling.

Pairs with upstream Prophesee box filtering and COCO formatting helpers passed via
the code dictionary.
"""
import contextlib, io
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CAM = {"gen1": (("car", "pedestrian"), 30, 10, 240, 304), "gen4": (("pedestrian", "two-wheeler", "car"), 60, 20, 720, 1280)}


class FastAP:
    def __init__(self, code, units, camera="gen1", height=None, width=None, downsampled_by_2=False):
        classes, mdiag, mside, H, W = CAM[camera]
        if downsampled_by_2:
            mdiag //= 2; mside //= 2
        H = height or H; W = width or W
        flt = lambda x: code["filter_boxes"](x, int(5e5), mdiag, mside)
        mt = code["coco"]._match_times
        fg, fd, self.unit_img = [], [], []
        self.n_units = len(units)
        for u, (gl, pl) in enumerate(units):
            for g, p in zip(gl, pl):
                g, p = flt(g), flt(p)
                ts = np.unique(g["t"])
                gw, dw = mt(ts, g, p, 50000)
                fg += gw; fd += dw
                self.unit_img += [u] * len(gw)
        self.unit_img = np.asarray(self.unit_img, np.int64)
        self.order = [np.flatnonzero(self.unit_img == u) for u in range(self.n_units)]
        self.n_img = len(fg)
        cats = [{"id": i + 1, "name": c, "supercategory": "none"} for i, c in enumerate(classes)]
        self.K = len(cats)
        self.empty = sum(d.size for d in fd) == 0
        self.per = None
        if self.empty or self.n_img == 0:
            return
        ds, res = code["coco"]._to_coco_format(fg, fd, cats, height=H, width=W)
        with contextlib.redirect_stdout(io.StringIO()):
            cg = COCO(); cg.dataset = ds; cg.createIndex()
            cd = cg.loadRes(res)
            E = COCOeval(cg, cd, "bbox")
            E.params.imgIds = np.arange(1, self.n_img + 1, dtype=int)
            E.evaluate()
            E.accumulate(); E.summarize()
        self.ref_AP = float(E.stats[0]) * 100.0
        p = E.params
        self.T, self.R = len(p.iouThrs), len(p.recThrs)
        self.recThrs = p.recThrs
        A0 = list(p.areaRng).index([0 ** 2, 1e5 ** 2])
        md = p.maxDets[-1]
        nA, nI = len(p.areaRng), len(p.imgIds)
        self.per = []
        for k in range(self.K):
            rows = []
            for i in range(nI):
                e = E.evalImgs[k * nA * nI + A0 * nI + i]
                if e is None:
                    rows.append(None); continue
                rows.append((np.asarray(e["dtScores"][:md], np.float64), np.asarray(e["dtMatches"][:, :md]), np.asarray(e["dtIgnore"][:, :md]),
                             int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))))
            self.per.append(rows)
        chk = self.ap(np.arange(self.n_units))
        assert abs(chk - self.ref_AP) < 1e-6, (chk, self.ref_AP)

    def images_of(self, unit_idx):
        order = [np.flatnonzero(self.unit_img == u) for u in range(self.n_units)]
        return np.concatenate([order[u] for u in unit_idx]) if len(unit_idx) else np.zeros(0, np.int64)

    def ap(self, unit_idx):
        if self.per is None:
            return 0.0 if self.empty and self.n_img else float("nan")
        order = self.order
        imgs = np.concatenate([order[u] for u in unit_idx]) if len(unit_idx) else np.zeros(0, np.int64)
        prec = -np.ones((self.T, self.R, self.K))
        for k in range(self.K):
            E = [self.per[k][i] for i in imgs if self.per[k][i] is not None]
            if not E:
                continue
            sc = np.concatenate([e[0] for e in E])
            inds = np.argsort(-sc, kind="mergesort")
            dtm = np.concatenate([e[1] for e in E], axis=1)[:, inds]
            dti = np.concatenate([e[2] for e in E], axis=1)[:, inds]
            npig = sum(e[3] for e in E)
            if npig == 0:
                continue
            tps = np.logical_and(dtm, np.logical_not(dti))
            fps = np.logical_and(np.logical_not(dtm), np.logical_not(dti))
            tp_sum = np.cumsum(tps, axis=1).astype(dtype=float)
            fp_sum = np.cumsum(fps, axis=1).astype(dtype=float)
            for t in range(self.T):
                tp, fp = tp_sum[t], fp_sum[t]
                nd = len(tp)
                rc = tp / npig
                pr = tp / (fp + tp + np.spacing(1))
                q = np.zeros((self.R,))
                if nd:
                    pr = np.maximum.accumulate(pr[::-1])[::-1]
                    ii = np.searchsorted(rc, self.recThrs, side="left")
                    ok = ii < nd
                    q[ok] = pr[ii[ok]]
                prec[t, :, k] = q
        v = prec[prec > -1]
        return float(np.mean(v)) * 100.0 if v.size else -100.0
