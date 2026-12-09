from dataclasses import dataclass

import numpy as np

IOU_THRS = np.linspace(0.5, 0.95, int(np.round((0.95 - 0.5) / 0.05)) + 1, endpoint=True)
REC_THRS = np.linspace(0.0, 1.00, int(np.round((1.00 - 0.0) / 0.01)) + 1, endpoint=True)
MAX_DETS = 100
_EPS = np.spacing(1)


@dataclass(frozen=True)
class APInterval:
    lo: float
    pt: float
    hi: float
    certifiable: bool
    envelope_kind: str
    images: int
    gt: int
    unsupported_queries: int = 0

    @property
    def width(self):
        return self.hi - self.lo

    def to_dict(self):
        return {"lo": self.lo, "pt": self.pt, "hi": self.hi, "width": self.width, "certifiable": self.certifiable, "envelope_kind": self.envelope_kind,
                "images": self.images, "gt": self.gt, "unsupported_queries": self.unsupported_queries}


def xyxy_to_xywh(b):
    b = np.asarray(b, np.float64).reshape(-1, 4)
    return np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1)


def iou_xywh(dt, gt):
    dt = np.asarray(dt, np.float64).reshape(-1, 4)
    gt = np.asarray(gt, np.float64).reshape(-1, 4)
    out = np.zeros((len(dt), len(gt)), np.float64)
    for g in range(len(gt)):
        gx, gy, gw, gh = gt[g]
        ga = gw * gh
        for d in range(len(dt)):
            dx, dy, dw, dh = dt[d]
            da = dw * dh
            w = min(dw + dx, gw + gx) - max(dx, gx)
            if w <= 0:
                continue
            h = min(dh + dy, gh + gy) - max(dy, gy)
            if h <= 0:
                continue
            i = w * h
            out[d, g] = i / (da + ga - i)
    return out


def _greedy(ious, thr):
    nd, ng = ious.shape
    gtm = np.zeros(ng, bool)
    dtm = np.zeros(nd, bool)
    for d in range(nd):
        best = min(thr, 1 - 1e-10)
        m = -1
        for g in range(ng):
            if gtm[g]:
                continue
            if ious[d, g] < best:
                continue
            best = ious[d, g]
            m = g
        if m == -1:
            continue
        gtm[m] = True
        dtm[d] = True
    return dtm


def _ap_from_prefix(tp, n_gt, nd):
    if nd == 0:
        return np.zeros(len(REC_THRS))
    tp = np.asarray(tp, np.float64)
    fp = np.arange(1, nd + 1, dtype=np.float64) - tp
    rc = tp / n_gt
    pr = (tp / (fp + tp + _EPS)).tolist()
    for i in range(nd - 1, 0, -1):
        if pr[i] > pr[i - 1]:
            pr[i - 1] = pr[i]
    q = np.zeros(len(REC_THRS))
    inds = np.searchsorted(rc, REC_THRS, side="left")
    for ri, pi in enumerate(inds):
        if pi < nd:
            q[ri] = pr[pi]
    return q


def _sorted_images(images):
    return sorted(images, key=lambda im: im["id"])


def evaluate(images, classes, iou_thrs=IOU_THRS, max_dets=MAX_DETS):
    images = _sorted_images(images)
    T = len(iou_thrs)
    precision = -np.ones((T, len(REC_THRS), len(classes)))
    lo_prec = -np.ones_like(precision)
    hi_prec = -np.ones_like(precision)
    for k, cls in enumerate(classes):
        per_t = [[] for _ in range(T)]
        scores, n_gt = [], 0
        bounds = [[] for _ in range(T)]
        for im in images:
            gm = np.asarray(im["gt_cls"]) == cls
            dm = np.asarray(im["dt_cls"]) == cls
            g = np.asarray(im["gt"], np.float64).reshape(-1, 4)[gm]
            d = np.asarray(im["dt"], np.float64).reshape(-1, 4)[dm]
            s = np.asarray(im["scores"], np.float64)[dm]
            if not len(g) and not len(d):
                continue
            order = np.argsort(-s, kind="mergesort")[:max_dets]
            d, s = d[order], s[order]
            n_gt += len(g)
            ious = iou_xywh(d, g)
            env = im.get("gt_env")
            lo_iou = hi_iou = None
            if env is not None:
                lo_iou, hi_iou = interval_iou(d, {k2: np.asarray(v)[gm] for k2, v in env.items()}, point=ious)
            scores.append(s)
            for t, thr in enumerate(iou_thrs):
                per_t[t].append(_greedy(ious, thr))
                if env is not None:
                    bounds[t].append(_edges(lo_iou, hi_iou, thr))
                else:
                    m = per_t[t][-1]
                    bounds[t].append(("exact", m))
        if n_gt == 0:
            continue
        if not scores:
            for t in range(T):
                precision[t, :, k] = 0
                lo_prec[t, :, k] = 0
                hi_prec[t, :, k] = 0
            continue
        allscores = np.concatenate(scores)
        inds = np.argsort(-allscores, kind="mergesort")
        nd = len(inds)
        img_of = np.concatenate([np.full(len(s), i) for i, s in enumerate(scores)])[inds]
        rank_in_img = np.concatenate([np.arange(len(s)) for s in scores])[inds]
        for t in range(T):
            tps = np.concatenate(per_t[t])[inds]
            tp = np.cumsum(tps).astype(np.float64)
            precision[t, :, k] = _ap_from_prefix(tp, n_gt, nd)
            lo, hi = _prefix_bounds(bounds[t], img_of, rank_in_img, tp, n_gt)
            lo_prec[t, :, k] = _ap_from_prefix(lo, n_gt, nd)
            hi_prec[t, :, k] = _ap_from_prefix(hi, n_gt, nd)
    return precision, lo_prec, hi_prec


def _mean(p):
    v = p[p > -1]
    return float(np.mean(v)) if v.size else float("nan")


def summarize(images, classes, iou_thrs=IOU_THRS, envelope_kind="exact", certifiable=None, unsupported=0):
    p, lo, hi = evaluate(images, classes, iou_thrs)
    n_gt = int(sum(len(im["gt"]) for im in images))
    exact = all(im.get("gt_env") is None for im in images)
    if certifiable is None:
        certifiable = exact or envelope_kind == "hard_kinematic_certificate"
    return APInterval(_mean(lo), _mean(p), _mean(hi), bool(certifiable), "exact" if exact else envelope_kind, len(images), n_gt, unsupported)


_ENV_KEYS = ("cx_lo", "cx_hi", "cy_lo", "cy_hi", "w_lo", "w_hi", "h_lo", "h_hi")
_NEAR = 1e-7
_CUTS = np.unique(np.r_[IOU_THRS, np.minimum(IOU_THRS, 1 - 1e-10)])


def _dn(v):
    return np.nextafter(v, -np.inf)


def _up(v):
    return np.nextafter(v, np.inf)


def _axis_bounds(lo_edge, size, clo, chi, glo, ghi):
    c_lo, c_hi = _dn(lo_edge + size / 2.0), _up(lo_edge + size / 2.0)
    far = np.maximum(_up(c_hi - clo), _up(chi - c_lo))
    near = np.maximum(0.0, np.maximum(_dn(clo - c_hi), _dn(c_lo - chi)))
    o_lo = np.minimum(np.minimum(size, glo), _dn(_dn(_dn(size + glo) / 2.0) - far))
    o_hi = np.minimum(np.minimum(size, ghi), _up(_up(_up(size + ghi) / 2.0) - near))
    return np.maximum(0.0, o_lo), np.maximum(0.0, o_hi)


def _iou_bounds(d, env):
    pw, ph = d[:, 2:3], d[:, 3:4]
    e = {k: np.asarray(env[k], np.float64)[None] for k in _ENV_KEYS}
    ox_lo, ox_hi = _axis_bounds(d[:, 0:1], pw, e["cx_lo"], e["cx_hi"], e["w_lo"], e["w_hi"])
    oy_lo, oy_hi = _axis_bounds(d[:, 1:2], ph, e["cy_lo"], e["cy_hi"], e["h_lo"], e["h_hi"])
    i_lo, i_hi = np.maximum(0.0, _dn(ox_lo * oy_lo)), _up(ox_hi * oy_hi)
    p_lo, p_hi = _dn(pw * ph), _up(pw * ph)
    g_lo, g_hi = np.maximum(0.0, _dn(e["w_lo"] * e["h_lo"])), _up(e["w_hi"] * e["h_hi"])
    den_hi = _up(_up(p_hi + g_hi) - i_lo)
    den_lo = _dn(_dn(p_lo + g_lo) - i_hi)
    lo = np.where((den_hi > 0) & (i_lo > 0), _dn(i_lo / np.where(den_hi > 0, den_hi, 1.0)), 0.0)
    hi = np.where(den_lo > 0, _up(i_hi / np.where(den_lo > 0, den_lo, 1.0)), 1.0)
    return np.nan_to_num(lo, nan=0.0).clip(0.0, 1.0), np.nan_to_num(hi, nan=1.0).clip(0.0, 1.0)


def _exact_axis(lo_edge, size, clo, chi, glo, ghi):
    c = lo_edge + size / 2
    far = max(abs(c - clo), abs(c - chi))
    near = 0 if clo <= c <= chi else min(abs(c - clo), abs(c - chi))
    return max(0, min(size, glo, (size + glo) / 2 - far)), max(0, min(size, ghi, (size + ghi) / 2 - near))


def exact_iou_bounds(d_xywh, env_row):
    from fractions import Fraction as F
    x, y, w, h = (F(float(v)) for v in d_xywh)
    e = {k: F(float(env_row[k])) for k in _ENV_KEYS}
    ox = _exact_axis(x, w, e["cx_lo"], e["cx_hi"], e["w_lo"], e["w_hi"])
    oy = _exact_axis(y, h, e["cy_lo"], e["cy_hi"], e["h_lo"], e["h_hi"])
    i_lo, i_hi = ox[0] * oy[0], ox[1] * oy[1]
    p = w * h
    den_hi = p + e["w_hi"] * e["h_hi"] - i_lo
    den_lo = p + e["w_lo"] * e["h_lo"] - i_hi
    lo = i_lo / den_hi if den_hi > 0 and i_lo > 0 else F(0)
    hi = min(F(1), i_hi / den_lo) if den_lo > 0 else F(1)
    return lo, hi


def _float_below(q):
    from fractions import Fraction as F
    f = float(q)
    return float(np.nextafter(f, -np.inf)) if F(f) > q else f


def _float_above(q):
    from fractions import Fraction as F
    f = float(q)
    return float(np.nextafter(f, np.inf)) if F(f) < q else f


def interval_iou(dt_xywh, env, point=None):
    d = np.asarray(dt_xywh, np.float64).reshape(-1, 4)
    n = len(env["cx_lo"])
    lo = np.zeros((len(d), n))
    hi = np.zeros((len(d), n))
    if not len(d) or not n:
        return lo, hi
    with np.errstate(all="ignore"):
        lo, hi = _iou_bounds(d, env)
    finite = np.all([np.isfinite(np.asarray(env[k], np.float64)) for k in _ENV_KEYS], axis=0)
    near = (np.abs(lo[..., None] - _CUTS).min(-1) < _NEAR) | (np.abs(hi[..., None] - _CUTS).min(-1) < _NEAR)
    for di, gi in zip(*np.nonzero(near & finite[None] & np.all(np.isfinite(d), 1)[:, None])):
        q_lo, q_hi = exact_iou_bounds(d[di], {k: env[k][gi] for k in _ENV_KEYS})
        lo[di, gi] = min(lo[di, gi], _float_below(q_lo))
        hi[di, gi] = max(hi[di, gi], _float_above(q_hi))
    if point is not None:
        point = np.asarray(point, np.float64).reshape(lo.shape)
        lo, hi = np.minimum(lo, point), np.maximum(hi, point)
    return lo.clip(0.0, 1.0), hi.clip(0.0, 1.0)


def _edges(lo_iou, hi_iou, thr):
    cut = min(thr, 1 - 1e-10)
    must = [set(np.flatnonzero(lo_iou[d] >= cut).tolist()) for d in range(lo_iou.shape[0])]
    may = [set(np.flatnonzero(hi_iou[d] >= cut).tolist()) for d in range(hi_iou.shape[0])]
    return ("interval", must, may)


class _Kuhn:
    def __init__(self):
        self.match_g = {}
        self.adj = []
        self.size = 0

    def add(self, edges):
        self.adj.append(sorted(edges))
        d = len(self.adj) - 1
        if self._augment(d, set()):
            self.size += 1

    def _augment(self, d, seen):
        for g in self.adj[d]:
            if g in seen:
                continue
            seen.add(g)
            if g not in self.match_g or self._augment(self.match_g[g], seen):
                self.match_g[g] = d
                return True
        return False


def _prefix_bounds(per_img, img_of, rank_in_img, tp, n_gt):
    nd = len(img_of)
    if all(b[0] == "exact" for b in per_img):
        return tp.copy(), tp.copy()
    lo = np.zeros(nd)
    hi = np.zeros(nd)
    state = {}
    total_lo = total_hi = 0
    for k in range(nd):
        i, r = int(img_of[k]), int(rank_in_img[k])
        b = per_img[i]
        st = state.setdefault(i, {"lo": 0, "hi": 0, "kuhn": _Kuhn(), "any_must": False, "single": set(), "exact_tp": 0})
        old_lo, old_hi = st["lo"], st["hi"]
        if b[0] == "exact":
            st["exact_tp"] += int(b[1][r])
            st["lo"] = st["hi"] = st["exact_tp"]
        else:
            must, may = b[1][r], b[2][r]
            if must:
                st["any_must"] = True
                if len(may) == 1 and must == may:
                    st["single"] |= may
            st["lo"] = max(1 if st["any_must"] else 0, len(st["single"]))
            st["kuhn"].add(may)
            st["hi"] = st["kuhn"].size
        total_lo += st["lo"] - old_lo
        total_hi += st["hi"] - old_hi
        lo[k], hi[k] = total_lo, total_hi
        if not (0 <= lo[k] <= tp[k] <= hi[k] <= min(k + 1, n_gt)):
            raise AssertionError(f"prefix bound order broken at rank {k + 1}: {lo[k]} <= {tp[k]} <= {hi[k]} <= {min(k + 1, n_gt)}")
    return lo, hi


def kendall_tau_b(a, b):
    n, c, d, ta, tb = len(a), 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            sa, sb = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
            if sa == 0 and sb == 0:
                continue
            if sa == 0:
                ta += 1
            elif sb == 0:
                tb += 1
            elif sa == sb:
                c += 1
            else:
                d += 1
    den = np.sqrt(float((c + d + ta) * (c + d + tb)))
    return float((c - d) / den) if den else None


def pair_gap(a, b):
    return [a.lo - b.hi, a.hi - b.lo]


def displayed(x, digits=2):
    from decimal import Decimal
    return Decimal(f"{100 * x:.{digits}f}")


def certified_order(a, b, same_protocol=True, digits=None):
    if not (same_protocol and a.certifiable and b.certifiable):
        return None
    sep = (lambda u, v: u > v) if digits is None else (lambda u, v: u > v and displayed(u, digits) > displayed(v, digits))
    if sep(a.lo, b.hi):
        return 1
    if sep(b.lo, a.hi):
        return -1
    return 0
