import argparse
import hashlib
import io
import json
import math
import os
import stat
import sys
import time
import zipfile
from dataclasses import dataclass

import numpy as np

from . import _dataset_io as IO
from . import _manifests as M

COMMANDS = ("inspect", "audit", "eval-clock", "bench")

HELP = """inspect FILE [--window-us N] [--allow-sealed-test] [--json]
  Format, geometry, event count, duration, polarity counts, timestamp order and the per-window >=256 cell census
audit TARGET [--dataset NAME] [--split SPLIT] [--labels BBOX.npy] [--window-us N] [--strict] [--full] [--allow-sealed-test] [--json]
  One file: reader order and polarity, counter overflow, label-clock phase. A dataset folder: pinned integrity, capture leakage
  across splits, phase locking, timestamp and polarity shortcuts, coverage; exit 1 on a strict finding
eval-clock SCORES.json [--json]
  Physical-clock AP loss, Kendall tau against the offline order and pairwise reversals, without inference
bench --model M1[,M2] --dataset NAME --clock jetson25w|blackwell|live|custom:PATH [--split SPLIT] [--max-clips N] [--out-json P] [--out-md P]
  Physical-clock leaderboard: causal replay on a modeled device, COCO AP with partial-identification bounds; bench --help lists the options
Sealed official test splits, and label files under them, are refused before any read unless --allow-sealed-test is given.
Compressed HDF5 (Gen1 .dat.h5, M3ED, FRED) needs a native libhdf5: install h5py or set EVENT_VISION_SDK_HDF5_LIBRARY to a libhdf5.so.
DVSCLEAN files and the HDF5 label probes read through h5py (the datasets extra)."""


def _census(path, window_us):
    import event_vision_sdk as ue
    rec = ue.open(os.fspath(path))
    geometry = rec.geometry
    if geometry is None:
        raise ValueError(f"{path}: the recording does not state its sensor geometry")
    w, h = int(geometry[0]), int(geometry[1])
    s = {"format": rec.format, "width": w, "height": h, "events": 0, "on": 0, "off": 0, "bad_polarity": 0, "outside": 0,
         "t_first": None, "t_last": None, "regressions": 0, "windows": 0, "cells_ge_256": 0, "cells_gt_32767": 0,
         "windows_with_overflow": 0, "max_cell": 0, "odd_t": 0}
    xs, ys = np.zeros(w, np.int64), np.zeros(h, np.int64)
    gaps = {"min": None, "gcd": 0, "n": 0, "mult": {2: 0, 4: 0, 8: 0, 16: 0}}
    last = None
    for ev in rec.stream(delta_t=int(window_us)):
        x, y, p, t = (np.asarray(ev[k]) for k in ("x", "y", "p", "t"))
        if not len(t):
            continue
        n = len(t)
        s["events"] += n
        s["windows"] += 1
        on = int((p == 1).sum())
        s["on"] += on
        s["off"] += int((p == 0).sum())
        s["bad_polarity"] += n - on - int((p == 0).sum())
        s["t_first"] = int(t[0]) if s["t_first"] is None else s["t_first"]
        s["regressions"] += int((np.diff(t) < 0).sum()) + int(last is not None and t[0] < last)
        last = int(t[-1])
        s["t_last"] = last if s["t_last"] is None else max(s["t_last"], last)
        s["odd_t"] += int((t & 1).sum())
        inside = (x < w) & (y < h)
        s["outside"] += int(n - inside.sum())
        xi, yi, pi = x[inside].astype(np.int64), y[inside].astype(np.int64), (p[inside] & 1).astype(np.int64)
        xs += np.bincount(xi, minlength=w)[:w]
        ys += np.bincount(yi, minlength=h)[:h]
        cells = np.bincount((pi * h + yi) * w + xi)
        top = int(cells.max(initial=0))
        s["max_cell"] = max(s["max_cell"], top)
        over = int((cells >= 256).sum())
        s["cells_ge_256"] += over
        s["cells_gt_32767"] += int((cells > 32767).sum())
        s["windows_with_overflow"] += int(over > 0)
        u = np.unique(t)
        if len(u) > 1:
            d = np.diff(u)
            m = int(d.min())
            gaps["min"] = m if gaps["min"] is None else min(gaps["min"], m)
            gaps["gcd"] = int(np.gcd.reduce(np.append(d, gaps["gcd"])))
            gaps["n"] += len(d)
            for k in gaps["mult"]:
                gaps["mult"][k] += int((d % k == 0).sum())
    s["duration_us"] = None if s["t_first"] is None else s["t_last"] - s["t_first"]
    s["window_us"] = int(window_us)
    s["monotonic"] = s["regressions"] == 0
    return s, xs, ys, gaps


def _skew(hist):
    n = hist.sum()
    if n == 0:
        return 0.0
    v = np.arange(len(hist), dtype=np.float64)
    mu = (hist * v).sum() / n
    var = (hist * (v - mu) ** 2).sum() / n
    return 0.0 if var == 0 else float((hist * (v - mu) ** 3).sum() / n / var ** 1.5)


def _rayleigh_p(theta):
    n = len(theta)
    r = abs(np.exp(1j * theta).sum())
    p = math.exp(math.sqrt(1 + 4 * n + 4 * (n * n - r * r)) - (1 + 2 * n))
    return min(1.0, max(0.0, p)), r / n


def _ks_uniform_p(u):
    n = len(u)
    u = np.sort(u)
    i = np.arange(1, n + 1)
    d = float(max((i / n - u).max(), (u - (i - 1) / n).max()))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, min(1.0, max(0.0, p))


def _labels(path, window_us):
    boxes = np.load(os.fspath(path))
    names = boxes.dtype.names or ()
    key = "t" if "t" in names else "ts" if "ts" in names else None
    if key is None:
        raise ValueError(f"{path}: labels need a 't' or 'ts' field")
    t = np.unique(np.asarray(boxes[key], dtype=np.int64))
    out = {"labels": int(len(boxes)), "label_times": int(len(t)), "window_us": int(window_us)}
    if len(t) < 2:
        out.update(rayleigh_p=None, ks_p=None, phase_locked=None)
        return out
    phase = (t % window_us) / window_us
    rp, rbar = _rayleigh_p(2 * math.pi * phase)
    d, kp = _ks_uniform_p(phase)
    out.update(distinct_phases=int(len(np.unique(t % window_us))), rayleigh_r=rbar, rayleigh_p=rp, ks_d=d, ks_p=kp, phase_locked=bool(kp < 1e-3 and rp < 1e-3))
    return out


def guard_sealed(path, dataset=None, allow=False, what="input"):
    why = M.sealed_reason(path, dataset)
    if why and not allow:
        raise SealedSplitError(f"{what} {why}; refusing to read it without allow_sealed_test=True (--allow-sealed-test)")


def inspect(path, window_us=50_000, *, allow_sealed_test=False):
    guard_sealed(path, allow=allow_sealed_test)
    s, _, _, _ = _census(path, window_us)
    keys = ("format", "width", "height", "events", "duration_us", "t_first", "t_last", "on", "off", "bad_polarity", "monotonic", "regressions",
            "window_us", "windows", "cells_ge_256", "windows_with_overflow", "max_cell")
    return {"path": os.fspath(path), **{k: s[k] for k in keys}}


def audit(path, labels=None, window_us=50_000, *, allow_sealed_test=False):
    guard_sealed(path, allow=allow_sealed_test)
    if labels is not None:
        guard_sealed(labels, allow=allow_sealed_test, what="labels")
    s, xs, ys, gaps = _census(path, window_us)
    n = s["events"]
    reader = {"events": n, "monotonic": s["monotonic"], "regressions": s["regressions"], "bad_polarity": s["bad_polarity"], "outside_geometry": s["outside"],
              "ok": s["monotonic"] and s["bad_polarity"] == 0 and s["outside"] == 0}
    overflow = {"window_us": s["window_us"], "windows": s["windows"], "uint8_cells_ge_256": s["cells_ge_256"], "int16_cells_gt_32767": s["cells_gt_32767"],
                "windows_with_uint8_overflow": s["windows_with_overflow"], "max_cell": s["max_cell"], "ok": s["cells_ge_256"] == 0}
    marg = {"x_skew": _skew(xs), "y_skew": _skew(ys), "on_fraction": s["on"] / n if n else None, "odd_t_fraction": s["odd_t"] / n if n else None,
            "min_timestamp_gap": gaps["min"], "timestamp_gap_gcd": gaps["gcd"],
            "gap_multiple_fraction": {str(k): (v / gaps["n"] if gaps["n"] else None) for k, v in gaps["mult"].items()}}
    probes = {"reader": reader, "overflow": overflow, "marginals": marg}
    if labels is not None:
        probes["label_phase"] = _labels(labels, window_us)
    findings = []
    if not reader["ok"]:
        findings.append("reader: timestamps regress, polarities fall outside {0,1} or events fall outside the geometry")
    if not overflow["ok"]:
        findings.append(f"overflow: {s['cells_ge_256']} pixel-polarity cells reach 256 events in a {window_us} us window; a uint8 counter that wraps mod 256 misreads them")
    if probes.get("label_phase", {}).get("phase_locked"):
        findings.append("labels: label times are phase-locked to the window clock")
    return {"path": os.fspath(path), "format": s["format"], "width": s["width"], "height": s["height"], "probes": probes, "findings": findings}


def _kendall(a, b):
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
    den = math.sqrt((c + d + ta) * (c + d + tb))
    return (c - d) / den if den else None


def eval_clock(scores):
    if isinstance(scores, (str, os.PathLike)):
        with open(scores) as f:
            scores = json.load(f)
    if isinstance(scores, dict):
        methods = scores["methods"] if "methods" in scores else {k: v for k, v in scores.items() if k != "published_order"}
    else:
        methods = scores
    if isinstance(methods, dict):
        methods = [{"name": k, **v} for k, v in methods.items()]
    rows = []
    for m in methods:
        if "clock_ap" in m:
            clock = float(m["clock_ap"])
        elif "phase_ap" in m:
            clock = float(np.mean(m["phase_ap"]))
        else:
            raise ValueError(f"method {m.get('name')!r} needs clock_ap or phase_ap")
        off = float(m["offline_ap"])
        rows.append({"name": str(m["name"]), "offline_ap": off, "clock_ap": clock, "ap_loss": off - clock,
                     "phase_spread": float(np.ptp(m["phase_ap"])) if "phase_ap" in m else None})
    if len(rows) < 2:
        raise ValueError("eval-clock needs at least two methods")
    published = scores.get("published_order") if isinstance(scores, dict) else None
    if published:
        rank = {name: len(published) - i for i, name in enumerate(published)}
        missing = [r["name"] for r in rows if r["name"] not in rank]
        if missing:
            raise ValueError(f"published_order misses {missing}")
        offline_key = [rank[r["name"]] for r in rows]
    else:
        offline_key = [r["offline_ap"] for r in rows]
    clock_key = [r["clock_ap"] for r in rows]
    reversals = []
    for i in range(len(rows)):
        for j in range(len(rows)):
            if offline_key[i] > offline_key[j] and clock_key[i] < clock_key[j]:
                reversals.append({"offline_ahead": rows[i]["name"], "clock_ahead": rows[j]["name"], "clock_gap": clock_key[j] - clock_key[i]})
    rows_sorted = sorted(rows, key=lambda r: -r["clock_ap"])
    return {"methods": rows_sorted, "kendall_tau": _kendall(offline_key, clock_key), "pairs": len(rows) * (len(rows) - 1) // 2,
            "reversals": reversals, "offline_order": [rows[i]["name"] for i in np.argsort([-k for k in offline_key], kind="stable")],
            "clock_order": [r["name"] for r in rows_sorted]}


PERIODS_US = (50_000, 33_333, 20_000, 10_000)
SEED = "openevent-audit-v1"
BUDGET_S = 2.0
_SPLITS = {"train", "val", "test", "val30", "mini-val", "validation", "valid", "simulated_data", "real_data", "all"}
_SPLIT_ALIAS = {"validation": "val", "valid": "val", "simulated_data": "simulated", "real_data": "real"}
_SMALL = 4 << 20
_HASH_RATE = 600e6


class SealedSplitError(PermissionError):
    pass


@dataclass(frozen=True)
class AuditReport:
    target: str
    dataset: object
    split: object
    integrity: dict
    inventory: dict
    leakage: dict
    probes: dict
    coverage: dict
    issues: tuple

    @property
    def errors(self):
        return tuple(i for i in self.issues if i["severity"] == "error")

    @property
    def ok(self):
        return not self.errors

    def to_dict(self):
        return {"target": self.target, "dataset": self.dataset, "split": self.split, "ok": self.ok, "integrity": self.integrity,
                "inventory": self.inventory, "leakage": self.leakage, "probes": self.probes, "coverage": self.coverage, "issues": list(self.issues)}


_SHARES = {"integrity": 0.30, "leakage": 0.15, "archives": 0.05, "label_phase": 0.15, "reader": 0.20, "shortcuts": 0.20}
_DET_LIMITS = {"integrity": 4, "leakage": 32, "archives": 16, "label_phase": 8, "reader": 2, "shortcuts": 2}
_DET_FREE_CAP = 256
_DET_HASH_BYTES = 256 << 20


class _Clock:
    def __init__(self, full, budget=BUDGET_S):
        self.full, self.t0, self.budget = full, time.perf_counter(), budget
        self.deadline = self.t0 + budget
        self._limit = None
        self._used = 0
        self._free_used = 0
        self._bytes_used = 0

    def stage(self, name):
        self.deadline = time.perf_counter() + self.budget * _SHARES.get(name, 0.20)
        self._limit = _DET_LIMITS.get(name)
        self._used = 0
        self._free_used = 0
        self._bytes_used = 0

    def left(self):
        return math.inf if self.full else self.deadline - time.perf_counter()

    def ok(self, cost=0.0, free=False, nbytes=0):
        if self.full:
            return True
        if free and self._free_used < _DET_FREE_CAP:
            self._free_used += 1
            return True
        if nbytes and self._bytes_used + nbytes > _DET_HASH_BYTES:
            return False
        if self._limit is not None and self._used >= self._limit:
            return False
        self._used += 1
        self._bytes_used += nbytes
        return True


def rank(key):
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def roc_auc(scores, labels):
    s = np.asarray(scores, np.float64).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    if s.shape != y.shape:
        raise ValueError("scores and labels differ in length")
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(s, kind="stable")
    s, y = s[order], y[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    p_g = np.add.reduceat(y.astype(np.int64), starts)
    n_g = np.add.reduceat((~y).astype(np.int64), starts)
    n_before = np.cumsum(n_g) - n_g
    num = (p_g.astype(np.float64) * (n_before.astype(np.float64) + n_g.astype(np.float64) / 2.0)).sum()
    return float(num / (float(pos) * float(neg)))


def rayleigh(u):
    n = len(u)
    z = np.exp(2j * np.pi * np.asarray(u, np.float64))
    r = float(abs(z.mean()))
    nr = n * r
    p = math.exp(-4.0 * nr * nr / (math.sqrt(1.0 + 4.0 * n + 4.0 * (n * n - nr * nr)) + 1.0 + 2.0 * n))
    return r, min(1.0, max(0.0, p))


def kolmogorov_sf(lam):
    if lam <= 0:
        return 1.0
    if lam < 1.18:
        s = sum(math.exp(-((2 * k - 1) ** 2) * math.pi ** 2 / (8.0 * lam * lam)) for k in range(1, 8))
        return min(1.0, max(0.0, 1.0 - math.sqrt(2.0 * math.pi) / lam * s))
    s = sum((-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam) for k in range(1, 101))
    return min(1.0, max(0.0, 2.0 * s))


def ks_uniform(u):
    n = len(u)
    u = np.sort(np.asarray(u, np.float64))
    i = np.arange(1, n + 1)
    d = float(max((i / n - u).max(), (u - (i - 1) / n).max()))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    return d, kolmogorov_sf(lam)


def phase_lock(times_us, periods=PERIODS_US):
    t = np.unique(np.asarray(times_us, np.int64))
    out = {}
    for period in periods:
        row = {"n": int(len(t))}
        if len(t) < 2:
            row.update(R=None, rayleigh_p=None, ks_d=None, ks_p=None, modal_1ms_frac=None, locked=False)
            out[str(period)] = row
            continue
        rem = np.mod(t, period)
        u = rem / float(period)
        r, rp = rayleigh(u)
        d, kp = ks_uniform(u)
        ms = rem // 1000
        modal = float(np.bincount(ms).max() / len(ms))
        row.update(R=r, rayleigh_p=rp, ks_d=d, ks_p=kp, modal_1ms_frac=modal, locked=bool(len(t) >= 32 and (r >= 0.8 or modal >= 0.8)))
        out[str(period)] = row
    return out


def counter_probe(counts, cutoff=10, modulus=256):
    c = np.asarray(counts)
    ge256 = int((c >= 256).sum())
    ge32768 = int((c >= 32768).sum())
    wrap = int(((c >= modulus) & (np.mod(c, modulus) <= cutoff)).sum())
    return {"cells": int(c.size), "max_count": int(c.max(initial=0)), "cells_ge_256": ge256, "cells_ge_32768": ge32768,
            "uint8_wrap_into_display": wrap, "uint8_ok": ge256 == 0, "int16_ok": ge32768 == 0}


def _blackwell():
    from .theory import blackwell_ambiguous_pairs
    r = blackwell_ambiguous_pairs(cutoff=10, modulus=256)
    return {k: r[k] for k in ("cutoff", "modulus", "displays", "wrap_ambiguous", "saturate_ambiguous")}


def _qo_bins(dt):
    dt = np.asarray(dt, np.float64)
    out = np.full(dt.shape, -1, np.int64)
    ok = np.isfinite(dt) & (dt >= 0)
    out[ok] = np.floor(4.0 * np.log2(dt[ok] + 1.0)).astype(np.int64)
    return out


def shortcut_features(x, y, p, t_us, w, h):
    t = np.asarray(t_us, np.int64)
    n = len(t)
    prev = np.full(n, np.nan)
    nxt = np.full(n, np.nan)
    if n > 1:
        d = np.diff(t).astype(np.float64)
        prev[1:] = d
        nxt[:-1] = d
    dmin = np.fmin(prev, nxt)
    pv = np.asarray(p)
    uniq, pinv = np.unique(pv, return_inverse=True)
    if len(uniq) > 256:
        qs = np.quantile(pv.astype(np.float64), np.linspace(0, 1, 65)[1:-1])
        pinv = np.searchsorted(qs, pv, side="right")
    gx = np.minimum(63, (64 * np.asarray(x, np.int64)) // max(w, 1))
    gy = np.minimum(35, (36 * np.asarray(y, np.int64)) // max(h, 1))
    pb = (pinv > 0).astype(np.int64) if len(uniq) <= 2 else np.minimum(pinv, 1)
    return {"polarity": pinv.astype(np.int64), "t_mod_100": np.mod(t, 100), "t_mod_1000": np.mod(t, 1000), "dt_prev": _qo_bins(prev),
            "dt_min": _qo_bins(dmin), "xy": gy * 64 + gx, "xyp": (pb * 36 + gy) * 64 + gx}


def oof_scores(feature, label, folds):
    feature = np.asarray(feature, np.int64)
    label = np.asarray(label).astype(bool)
    out = np.full(len(feature), np.nan)
    shift = feature - feature.min(initial=0)
    size = int(shift.max(initial=0)) + 1
    for f in np.unique(folds[folds >= 0]):
        test = folds == f
        train = (folds >= 0) & ~test
        if not train.any() or not test.any():
            continue
        prior = float(label[train].mean())
        pos = np.bincount(shift[train], weights=label[train].astype(np.float64), minlength=size)
        tot = np.bincount(shift[train], minlength=size).astype(np.float64)
        out[test] = (pos[shift[test]] + 2.0 * prior) / (tot[shift[test]] + 2.0)
    return out


def blocked_folds(n, k=5, gap=64):
    folds = np.full(n, -1, np.int64)
    if n < k * (gap + 2):
        return folds
    edges = np.linspace(0, n, k + 1).astype(np.int64)
    for i in range(k):
        a, b = edges[i] + (gap if i else 0), edges[i + 1] - (gap if i < k - 1 else 0)
        folds[a:b] = i
    return folds


def shortcut_auc(features, label, folds, flag=0.80):
    rows = {}
    for name, f in features.items():
        ok = folds >= 0
        if name in ("dt_prev", "dt_min"):
            ok = ok & (f >= 0)
        s = oof_scores(f[ok], label[ok], folds[ok])
        good = np.isfinite(s)
        auc = roc_auc(s[good], label[ok][good]) if good.any() else None
        rows[name] = {"auc": auc, "n": int(good.sum()), "folds": int(len(np.unique(folds[ok][good]))) if good.any() else 0,
                      "flagged": bool(auc is not None and max(auc, 1 - auc) >= flag)}
    return rows


def _split_of(rel, given):
    for seg in M._norm(rel).split("/")[:-1]:
        s = seg.lower()
        if s in _SPLITS:
            return _SPLIT_ALIAS.get(s, s)
    return given or "unsplit"


def _walk(target, dataset, allow_sealed):
    target = os.path.abspath(os.path.expanduser(os.fspath(target)))
    why = M.sealed_reason(target, dataset)
    if why and not allow_sealed:
        raise SealedSplitError(f"{why}; refusing to read it without allow_sealed_test=True")
    if os.path.islink(target) and os.path.isdir(target):
        target = os.path.realpath(target)
    files, sealed, links = [], [], []
    if os.path.isfile(target) or os.path.islink(target):
        st = os.lstat(target)
        if stat.S_ISLNK(st.st_mode):
            links.append(os.path.basename(target))
        else:
            files.append((target, os.path.basename(target), st))
        return target, files, sealed, links
    if not os.path.isdir(target):
        raise FileNotFoundError(f"{target}: no such file or folder")
    for here, dirs, names in os.walk(target, followlinks=False):
        keep = []
        for d in sorted(dirs):
            full = os.path.join(here, d)
            if os.path.islink(full):
                links.append(os.path.relpath(full, target))
                continue
            why = M.sealed_reason(full, dataset)
            if why and not allow_sealed:
                sealed.append({"path": os.path.relpath(full, target), "reason": why})
                continue
            keep.append(d)
        dirs[:] = keep
        for n in sorted(names):
            full = os.path.join(here, n)
            st = os.lstat(full)
            rel = os.path.relpath(full, target)
            if stat.S_ISLNK(st.st_mode):
                links.append(rel)
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            why = M.sealed_reason(full, dataset)
            if why and not allow_sealed:
                sealed.append({"path": rel, "reason": why})
                continue
            files.append((full, rel, st))
    return target, files, sealed, links


def _guess(files):
    best, score = None, 0
    for name in M.SPECS:
        k = sum(M.parse(name, rel) is not None for _, rel, _ in files)
        if k > score:
            best, score = name, k
    return best


def _sha256(path, alg="sha256"):
    h = hashlib.new(alg)
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 22), b""):
            h.update(part)
    return h.hexdigest()


def _fingerprint(path, size):
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 16))
        if size > 1 << 17:
            f.seek(size - (1 << 16))
            h.update(f.read(1 << 16))
    return h.hexdigest()


def _membership(dataset):
    if dataset is None:
        return {}
    try:
        man = M.manifest(dataset, None)
    except (KeyError, ValueError):
        return {}
    return {e.logical_path.split("/")[-1]: e.split for e in man.entries if e.split not in (None, "all")}


class _Ctx:
    def __init__(self, target, dataset, split, labels, strict, full, allow_sealed, window_us):
        self.dataset, self.split, self.labels, self.strict, self.full = dataset, split, labels, strict, full
        self.allow_sealed, self.window_us = allow_sealed, int(window_us)
        self.clock = _Clock(full)
        self.issues = []
        self.coverage = {}
        self.hashes = {}
        self.root, self.files, self.sealed, self.links = _walk(target, dataset, allow_sealed)

    def issue(self, severity, check, message):
        self.issues.append({"severity": severity, "check": check, "message": message})

    def cover(self, check, planned, inspected, skipped=0, unsupported=0, note=""):
        row = {"planned": int(planned), "inspected": int(inspected), "skipped": int(skipped), "unsupported": int(unsupported),
               "complete": bool(planned == inspected and not skipped)}
        if note:
            row["note"] = note
        self.coverage[check] = row

    def digest(self, full_path, size, alg="sha256"):
        key = (full_path, alg)
        if key in self.hashes:
            return self.hashes[key]
        if not self.clock.ok(size / _HASH_RATE, free=(size <= _SMALL), nbytes=size):
            return None
        self.hashes[key] = _sha256(full_path, alg)
        return self.hashes[key]


def _manifest(c):
    try:
        return M.manifest(c.dataset, c.split) if c.dataset else None
    except KeyError:
        return None


def _inventory(c):
    rows = []
    man = _manifest(c)
    subset = {e.logical_path.split("/")[-1] for e in man.entries} if man is not None and man.entries and man.parent_split else None
    member = _membership(c.dataset)
    for full, rel, st in c.files:
        k = M.parse(c.dataset, rel) if c.dataset else None
        base = M._norm(rel).split("/")[-1]
        split = _split_of(rel, None)
        if split == "unsplit":
            split = member.get(base) or c.split or "unsplit"
        if subset is not None and split in (c.split, man.parent_split):
            split = c.split if base in subset else man.parent_split
        rows.append({"full": full, "rel": M._norm(rel), "split": split, "size": st.st_size, "ino": (st.st_dev, st.st_ino),
                     "nlink": st.st_nlink, "key": k})
    c.rows = rows
    c.probe_rows = [r for r in rows if c.split is None or r["split"] == c.split] or rows
    parsed = [r for r in rows if r["key"] is not None]
    by_split = {}
    for r in parsed:
        s = by_split.setdefault(r["split"], {"files": 0, "bytes": 0, "captures": set(), "clips": set()})
        s["files"] += 1
        s["bytes"] += r["size"]
        s["captures"].add(r["key"].capture_id)
        s["clips"].add(r["key"].clip_id)
    inv = {"root": c.root, "files": len(rows), "parsed": len(parsed), "unparsed": len(rows) - len(parsed),
           "unparsed_examples": [r["rel"] for r in rows if r["key"] is None][:5], "symlinks_rejected": c.links[:20],
           "sealed_skipped": c.sealed[:20], "sealed_skipped_count": len(c.sealed),
           "splits": {k: {"files": v["files"], "bytes": v["bytes"], "captures": len(v["captures"]), "clips": len(v["clips"])} for k, v in sorted(by_split.items())}}
    if c.links:
        c.issue("error", "inventory", f"{len(c.links)} symbolic links rejected: {c.links[:3]}")
    if c.sealed:
        c.issue("info", "sealed", f"{len(c.sealed)} sealed test paths skipped before any read")
    c.cover("inventory", len(rows), len(rows))
    return inv


def _integrity(c):
    c.clock.stage("integrity")
    man = _manifest(c)
    if man is None or not man.entries:
        note = "no built-in manifest with file pins" if man is None else f"{man.scope}; {man.provenance}"
        c.cover("integrity", 0, 0, unsupported=len(c.rows), note=note)
        return {"status": "unverified", "manifest": None if man is None else man.to_dict() | {"entries": []}, "note": note}
    by_name = {}
    for r in c.rows:
        by_name.setdefault(r["rel"].split("/")[-1], []).append(r)
    expected = sorted(man.entries, key=lambda e: rank(e.logical_path))
    found, missing, size_bad, checked, matched, mism, skipped = [], [], [], 0, 0, [], 0
    for e in expected:
        hit = None
        for r in by_name.get(e.logical_path.split("/")[-1], []):
            if r["rel"] == e.logical_path or r["rel"].endswith("/" + e.logical_path) or e.logical_path.endswith(r["rel"]) or "/" not in e.logical_path:
                hit = r
                break
        if hit is None:
            missing.append(e.logical_path)
            continue
        found.append(hit)
        if e.size is not None and int(e.size) != hit["size"]:
            size_bad.append(e.logical_path)
            continue
        alg, want = ("sha256", e.sha256) if e.sha256 else ("md5", e.md5) if e.md5 else (None, None)
        if alg is None:
            continue
        got = c.digest(hit["full"], hit["size"], alg)
        if got is None:
            skipped += 1
            continue
        checked += 1
        if got == want:
            matched += 1
        else:
            mism.append(e.logical_path)
    pinned = sum(1 for e in expected if e.sha256 or e.md5)
    if size_bad or mism:
        status = "mismatch"
    elif not missing and checked == pinned and pinned == len(expected):
        status = "verified"
    elif matched:
        status = "partial_verified"
    else:
        status = "unverified"
    names = {e.logical_path.split("/")[-1] for e in man.entries}
    extra = sum(1 for r in c.rows if r["rel"].split("/")[-1] not in names)
    out = {"status": status, "manifest": {k: v for k, v in man.to_dict().items() if k != "entries"}, "expected": len(expected), "found": len(found),
           "missing": missing[:10], "missing_count": len(missing), "size_mismatch": size_bad[:10], "hash_mismatch": mism[:10], "hashed": checked,
           "hash_matched": matched, "hash_skipped_budget": skipped, "files_outside_manifest": extra,
           "algorithms": sorted({"sha256" if e.sha256 else "md5" for e in expected if e.sha256 or e.md5})}
    if status == "mismatch":
        c.issue("error", "integrity", f"{len(size_bad)} size and {len(mism)} hash mismatches against the {man.dataset}/{man.split} manifest")
    elif missing:
        c.issue("warn", "integrity", f"{len(missing)} of {len(expected)} manifest files are missing under {c.root}")
    c.cover("integrity", pinned, checked, skipped=skipped + len(missing), note="sizes checked for every found file" if found else "")
    return out


def _zip_members(path):
    with zipfile.ZipFile(path) as z:
        return [(i.filename, i.file_size, i.CRC) for i in z.infolist() if not i.is_dir()]


def _leakage(c):
    c.clock.stage("leakage")
    rows = [r for r in c.rows if r["key"] is not None]
    splits = sorted({r["split"] for r in rows})
    caps = {s: {r["key"].capture_id for r in rows if r["split"] == s} for s in splits}
    out = {"splits": splits, "capture_overlap": [], "city_overlap": [], "hardlinks": [], "content_duplicates": [], "archive_member_duplicates": [],
           "archive_duplicate_paths": []}
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            both = sorted(caps[a] & caps[b])
            if both:
                out["capture_overlap"].append({"splits": [a, b], "captures": both[:20], "count": len(both)})
                c.issue("error", "leakage", f"{len(both)} captures appear in both {a} and {b}: {both[:3]}")
    if c.dataset in ("dsec", "dsec-det"):
        cities = {s: {r["key"].group for r in rows if r["split"] == s} for s in splits}
        for i, a in enumerate(splits):
            for b in splits[i + 1:]:
                both = sorted(cities[a] & cities[b])
                if both:
                    out["city_overlap"].append({"splits": [a, b], "cities": both})
                    c.issue("warn", "leakage", f"cities {both} appear in both {a} and {b}; a city-held-out protocol fails")
    inos = {}
    for r in c.rows:
        inos.setdefault(r["ino"], []).append(r)
    for group in inos.values():
        if len({g["split"] for g in group}) > 1:
            out["hardlinks"].append([g["rel"] for g in group])
            c.issue("error", "leakage", f"one inode is shared across splits: {[g['rel'] for g in group]}")
    multi = [r for r in c.rows if r["nlink"] > 1]
    out["files_with_extra_links"] = len(multi)
    by_size = {}
    for r in c.rows:
        by_size.setdefault(r["size"], []).append(r)
    planned = inspected = skipped = 0
    for size, group in sorted(by_size.items()):
        if len(group) < 2 or len({g["split"] for g in group}) < 2 or size == 0:
            continue
        planned += len(group)
        fps = {}
        for g in group:
            if size <= _SMALL or c.full:
                d = c.digest(g["full"], size)
                kind = "sha256"
            elif c.clock.ok(0.001):
                d, kind = _fingerprint(g["full"], size), "head_tail"
            else:
                d = None
            if d is None:
                skipped += 1
                continue
            inspected += 1
            fps.setdefault((kind, d), []).append(g)
        for (kind, _), same in fps.items():
            if len({g["split"] for g in same}) > 1:
                out["content_duplicates"].append({"files": [g["rel"] for g in same], "evidence": kind})
                sev = "error" if kind == "sha256" else "warn"
                c.issue(sev, "leakage", f"same bytes ({kind}) across splits: {[g['rel'] for g in same][:4]}")
    c.cover("content_duplicates", planned, inspected, skipped)
    c.clock.stage("archives")
    zips = [r for r in c.rows if r["rel"].endswith(".zip")]
    seen_members = {}
    zp = zi = 0
    for r in sorted(zips, key=lambda r: rank(r["rel"])):
        zp += 1
        if not c.clock.ok(0.01):
            continue
        try:
            members = _zip_members(r["full"])
        except (zipfile.BadZipFile, OSError) as e:
            c.issue("error", "integrity", f"{r['rel']}: unreadable archive ({e})")
            continue
        zi += 1
        normed = [M._norm(os.path.normpath(n)).lower() for n, _, _ in members]
        dup = sorted({n for n in normed if normed.count(n) > 1}) if len(normed) != len(set(normed)) else []
        if dup:
            out["archive_duplicate_paths"].append({"archive": r["rel"], "members": dup[:10]})
            c.issue("error", "leakage", f"{r['rel']} holds duplicate member paths {dup[:3]}")
        for n, size, crc in members:
            if size >= 1024:
                seen_members.setdefault((size, crc), set()).add((r["split"], r["rel"], n))
    for (size, crc), where in seen_members.items():
        if len({w[0] for w in where}) > 1:
            out["archive_member_duplicates"].append({"size": size, "crc32": crc, "members": sorted(f"{w[1]}:{w[2]}" for w in where)[:6]})
    if out["archive_member_duplicates"]:
        c.issue("warn", "leakage", f"{len(out['archive_member_duplicates'])} archive members share size and CRC-32 across splits")
    c.cover("archives", zp, zi, zp - zi)
    return out


def _label_times(c):
    c.clock.stage("label_phase")
    per_clip, unsupported, planned = {}, 0, 0
    ds = c.dataset
    if c.labels is not None:
        guard_sealed(c.labels, ds, c.allow_sealed, what="labels")
        b = np.load(os.fspath(c.labels))
        key = "t" if "t" in (b.dtype.names or ()) else "ts"
        return {"labels": np.asarray(b[key], np.int64)}, 0, 1
    rows = sorted(c.probe_rows, key=lambda r: rank(r["rel"]))
    for r in rows:
        k = r["key"]
        if k is None:
            continue
        if ds in ("gen1", "1mpx") and k.role == "labels":
            planned += 1
            if c.clock.ok(0.02):
                b = np.load(r["full"])
                per_clip[k.clip_id] = np.asarray(b["t"], np.int64)
        elif ds == "dsec" and k.role == "disparity_timestamps":
            planned += 1
            if c.clock.ok(0.01):
                per_clip[k.clip_id] = np.loadtxt(r["full"], dtype=np.int64, ndmin=1)
        elif ds == "m3ed" and k.role == "pose_gt":
            planned += 1
            try:
                import h5py
            except ImportError:
                unsupported += 1
                continue
            if c.clock.ok(0.05):
                with h5py.File(r["full"], "r") as h:
                    per_clip[k.clip_id] = np.asarray(h["ts"][()], np.int64).ravel()
        elif ds == "fred" and k.role == "archive":
            planned += 1
            if c.clock.ok(0.05):
                try:
                    lab = IO.read_labels("fred", r["full"])
                except Exception:
                    lab = None
                if lab is None:
                    unsupported += 1
                else:
                    per_clip[k.clip_id] = np.asarray(lab["t"], np.int64)
    if ds == "dsec-det":
        for r in rows:
            if not r["rel"].endswith("_object_detections.zip"):
                continue
            with zipfile.ZipFile(r["full"]) as outer:
                for inner_name in sorted(outer.namelist()):
                    if not inner_name.endswith(".zip"):
                        continue
                    with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                        for n in sorted(inner.namelist(), key=rank):
                            if not n.endswith(".npy"):
                                continue
                            planned += 1
                            if not c.clock.ok(0.02):
                                continue
                            arr = np.load(io.BytesIO(inner.read(n)))
                            names = arr.dtype.names or ()
                            if "t" in names:
                                per_clip[f"{inner_name}:{n}"] = np.asarray(arr["t"], np.int64)
                            else:
                                unsupported += 1
    return per_clip, unsupported, planned


def _phase(c):
    per_clip, unsupported, planned = _label_times(c)
    if not per_clip:
        c.cover("label_phase", planned, 0, unsupported=unsupported, note="no label clock" if not planned or unsupported == planned else "")
        return {"status": "unsupported" if unsupported or not planned else "skipped"}
    pooled = np.concatenate([np.unique(v) for v in per_clip.values()])
    res = phase_lock(pooled)
    locked = [p for p, r in res.items() if r["locked"]]
    if locked:
        c.issue("warn", "probes", f"label times are phase-locked at {locked} us periods; p-values are descriptive for quantized stamps")
    c.cover("label_phase", planned, len(per_clip), skipped=planned - len(per_clip) - unsupported, unsupported=unsupported)
    return {"status": "measured", "clips": len(per_clip), "label_times": int(len(pooled)), "periods": res, "locked_periods": locked}


def _geometry(c, r):
    if c.dataset == "dvsclean":
        return IO.DVSCLEAN_GEOMETRY[IO.dvsclean_group(r["rel"])]
    return M.spec(c.dataset).sensor_wh


def _read_events(c, r, limit=None):
    if c.dataset == "dvsclean":
        rec = IO.DVSCleanRecording(r["full"])
        col = rec.columns(0, limit)
        return col["x"], col["y"], col["polarity"], col["t"], col["label"], rec.timestamp_dtype
    rec = IO.open_events(c.dataset, r["full"])
    ev = rec.read() if limit is None else next(iter(rec.stream(n_events=limit, layout="soa")), None)
    if ev is None:
        return None
    return (*_soa(ev), None, "int64")


def _soa(ev):
    return (np.asarray(ev["x"] if not hasattr(ev, "x") else ev.x, np.int64), np.asarray(ev["y"] if not hasattr(ev, "y") else ev.y, np.int64),
            np.asarray(ev["p"] if not hasattr(ev, "p") else ev.p), np.asarray(ev["t"] if not hasattr(ev, "t") else ev.t, np.int64))


_FULL_CHUNK = 2_000_000
_POLARITY_HEAD = 1_000_000
_COUNTER_KEYS = ("cells_ge_256", "cells_ge_32768", "uint8_wrap_into_display")


class _WindowReopened(Exception):
    pass


def _probe_file(chunks, w, h, window_us, max_windows=None):
    st = {"events": 0, "regressions": 0, "outside": 0, "windows": 0, "cells": 0, "max_count": 0, **{k: 0 for k in _COUNTER_KEYS}}
    head, need, last_t, t0, closed_below, pending = [], _POLARITY_HEAD, None, None, None, {}

    def flush(upto):
        for wv in sorted(k for k in pending if upto is None or k < upto):
            keys = pending.pop(wv)
            if max_windows is not None and st["windows"] >= max_windows:
                continue
            counts = np.bincount(np.concatenate(keys))
            pr = counter_probe(counts[counts > 0])
            st["windows"] += 1
            st["cells"] += pr["cells"]
            st["max_count"] = max(st["max_count"], pr["max_count"])
            for k in _COUNTER_KEYS:
                st[k] += pr[k]

    for x, y, p, t in chunks:
        if not len(t):
            continue
        st["events"] += len(t)
        st["regressions"] += int((np.diff(t) < 0).sum()) + int(last_t is not None and t[0] < last_t)
        last_t = t[-1]
        if need > 0:
            head.append(p[:need])
            need -= len(head[-1])
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        st["outside"] += int((~inside).sum())
        if not inside.any():
            continue
        xs, ys, ps, ts = x[inside], y[inside], (p[inside] > 0).astype(np.int64), t[inside]
        if t0 is None:
            t0 = ts[0]
        win = (ts - t0) // window_us
        bins = np.clip(((ts - t0) % window_us) * 10 // window_us, 0, 9)
        key = ((ps * 10 + bins) * h + ys) * w + xs
        order = np.argsort(win, kind="stable")
        for idx in np.split(order, np.flatnonzero(np.diff(win[order])) + 1):
            wv = int(win[idx[0]])
            if closed_below is not None and wv < closed_below:
                raise _WindowReopened(wv)
            pending.setdefault(wv, []).append(key[idx])
        upto = int(win[-1])
        flush(upto)
        closed_below = upto if closed_below is None else max(closed_below, upto)
    flush(None)
    st["polarity"] = np.unique(np.concatenate(head)) if head else np.zeros(0)
    return st


def _probe_stream(c, r, w, h):
    rec = IO.open_events(c.dataset, r["full"])
    try:
        return _probe_file((_soa(ev) for ev in rec.stream(n_events=_FULL_CHUNK, layout="soa")), w, h, c.window_us)
    except _WindowReopened:
        return _probe_file([_soa(IO.open_events(c.dataset, r["full"]).read())], w, h, c.window_us)


def _event_rows(c):
    roles = {"m3ed": ("data",), "fred": ("archive",)}.get(c.dataset, ("events",))
    return [r for r in sorted(c.probe_rows, key=lambda r: rank(r["rel"])) if r["key"] is not None and r["key"].role in roles]


def _reader_probes(c):
    c.clock.stage("reader")
    rows = _event_rows(c)
    spec = M.spec(c.dataset) if c.dataset else None
    if not rows or spec is None:
        c.cover("reader", 0, 0, note="no event files")
        return {"status": "skipped"}
    agg = {"files": 0, "events": 0, "regressions": 0, "raw_polarity_values": [], "nonbinary_polarity": 0, "outside": 0, "windows": 0}
    cnt = {"cells": 0, "max_count": 0, "cells_ge_256": 0, "cells_ge_32768": 0, "uint8_wrap_into_display": 0}
    limit = None if c.full else 2_000_000
    unsupported = 0
    unreadable = []
    for r in rows:
        if not c.clock.ok(0.2):
            break
        w, h = _geometry(c, r)
        try:
            if c.full and c.dataset != "dvsclean":
                st = _probe_stream(c, r, w, h)
            else:
                got = _read_events(c, r, limit)
                st = None if got is None else _probe_file([got[:4]], w, h, c.window_us, None if c.full else 64)
        except ImportError as e:
            unsupported += 1
            unreadable.append({"file": r["rel"], "error": f"optional adapter missing: {e}"[:200], "unsupported": True})
            continue
        except Exception as e:
            unsupported += 1
            unreadable.append({"file": r["rel"], "error": f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"})
            continue
        if st is None:
            continue
        agg["files"] += 1
        for k in ("events", "regressions", "outside", "windows"):
            agg[k] += st[k]
        vals = st["polarity"]
        agg["raw_polarity_values"] = sorted({*agg["raw_polarity_values"], *[float(v) for v in vals[:6]]})[:8]
        if not set(vals.tolist()) <= {0, 1} and not set(vals.tolist()) <= {-1, 1}:
            agg["nonbinary_polarity"] += 1
        cnt["cells"] += st["cells"]
        cnt["max_count"] = max(cnt["max_count"], st["max_count"])
        for k in _COUNTER_KEYS:
            cnt[k] += st[k]
    if agg["regressions"]:
        c.issue("error", "probes", f"timestamps regress {agg['regressions']} times in the raw reader order")
    if agg["nonbinary_polarity"]:
        c.issue("warn", "probes", f"{agg['nonbinary_polarity']} files store non-binary raw polarity {agg['raw_polarity_values'][:4]}")
    if cnt["cells_ge_256"]:
        c.issue("warn", "probes", f"{cnt['cells_ge_256']} pixel-polarity-bin cells reach 256 events; a uint8 counter wraps")
    failed = [u for u in unreadable if not u.get("unsupported")]
    if failed:
        c.issue("warn", "probes", f"the reader probe could not open {len(failed)} files: {failed[0]['error'][:160]}")
    c.cover("reader", len(rows), agg["files"], skipped=len(rows) - agg["files"] - unsupported, unsupported=unsupported,
            note="" if c.full else f"first {limit} events per file")
    return {"status": "measured" if agg["files"] else "unsupported", **agg, "unreadable": unreadable, "counters": {**cnt, "uint8_ok": cnt["cells_ge_256"] == 0, "int16_ok": cnt["cells_ge_32768"] == 0},
            "blackwell_wrap": _blackwell()}


def _shortcuts(c):
    c.clock.stage("shortcuts")
    spec = M.spec(c.dataset) if c.dataset else None
    if spec is None or not spec.event_labels:
        c.cover("shortcuts", 0, 0, note="no per-event labels")
        return {"status": "unsupported"}
    rows = _event_rows(c)
    per, bad, unlabeled = [], [], []
    limit = None if c.full else 400_000
    for r in rows:
        if per and not c.clock.ok(0.3):
            break
        try:
            x, y, p, t, lab, tdtype = _read_events(c, r, limit)
        except ImportError:
            c.cover("shortcuts", len(rows), 0, unsupported=len(rows), note="h5py is not installed")
            return {"status": "unsupported", "reason": "h5py is not installed"}
        except Exception as e:
            bad.append({"file": r["rel"], "error": f"{type(e).__name__}: {e}"[:200]})
            continue
        if lab is None:
            unlabeled.append(r["rel"])
            if not c.full and not per and len(unlabeled) >= 8:
                break
            continue
        w, h = _geometry(c, r)
        f = shortcut_features(x, y, p, t, w, h)
        per.append((r["key"].capture_id, f, np.asarray(lab) > 0.5, tdtype))
    if bad:
        c.issue("error", "probes", f"{len(bad)} files could not be read for the shortcut probe: {[b['file'] for b in bad[:3]]}")
    if unlabeled:
        c.issue("info", "probes", f"{len(unlabeled)} recordings carry no per-event labels; only the label-shortcut probe skips them")
    if not per:
        c.cover("shortcuts", len(rows), 0, skipped=len(rows) - len(unlabeled), unsupported=len(unlabeled), note="no labeled recordings" if unlabeled else "")
        return {"status": "unsupported" if unlabeled and not bad else "skipped", "unreadable": bad, "unlabeled": unlabeled[:20],
                "unlabeled_count": len(unlabeled)}
    caps = sorted({cap for cap, _, _, _ in per})
    feats = {k: np.concatenate([f[k] for _, f, _, _ in per]) for k in per[0][1]}
    label = np.concatenate([l for _, _, l, _ in per])
    if len(caps) >= 2:
        fold_of = {cap: i % 5 for i, cap in enumerate(sorted(caps, key=rank))}
        folds = np.concatenate([np.full(len(l), fold_of[cap], np.int64) for cap, _, l, _ in per])
        scheme = "capture-disjoint"
    else:
        folds = blocked_folds(len(label))
        scheme = "blocked-contiguous-gap64"
    res = shortcut_auc(feats, label, folds)
    flagged = [k for k, v in res.items() if v["flagged"]]
    if flagged:
        c.issue("warn", "probes", f"event labels are predictable from {flagged} alone (AUC >= 0.80); a model can learn the shortcut")
    c.cover("shortcuts", len(rows), len(per), skipped=len(rows) - len(per) - len(unlabeled), unsupported=len(unlabeled),
            note="" if c.full else f"first {limit} events per file")
    return {"status": "measured", "unreadable": bad, "unlabeled": unlabeled[:20], "unlabeled_count": len(unlabeled), "files": len(per), "captures": len(caps), "events": int(len(label)), "positive_fraction": float(label.mean()),
            "fold_scheme": scheme, "timestamp_dtype": sorted({d for _, _, _, d in per}), "features": res, "flagged": flagged}


def audit_dataset(target, *, dataset=None, split=None, labels=None, strict=False, full=False, allow_sealed_test=False, window_us=50_000):
    if int(window_us) <= 0:
        raise ValueError("window_us must be positive")
    ds = M.spec(dataset).name if dataset is not None else None
    if split is not None and ds is not None:
        spec = M.spec(ds)
        if split in spec.sealed_splits and not allow_sealed_test:
            raise SealedSplitError(f"{ds} split {split!r} is sealed; pass allow_sealed_test=True for a final evaluation only")
    if labels is not None:
        guard_sealed(labels, ds, allow_sealed_test, what="labels")
    c = _Ctx(target, ds, split, labels, strict, full, allow_sealed_test, window_us)
    if c.dataset is None:
        c.dataset = _guess(c.files)
    inventory = _inventory(c)
    integrity = _integrity(c)
    leakage = _leakage(c)
    probes = {"label_phase": _phase(c), "reader": _reader_probes(c), "shortcuts": _shortcuts(c)}
    c.coverage["mode"] = {"full": bool(full), "budget_s": None if full else BUDGET_S, "sampling": "full" if full else "deterministic-count",
                          "limits": None if full else dict(_DET_LIMITS), "elapsed_s": round(time.perf_counter() - c.clock.t0, 3),
                          "seed": SEED, "complete": all(v.get("complete", True) for v in c.coverage.values() if isinstance(v, dict))}
    rep = AuditReport(c.root, c.dataset, split, integrity, inventory, leakage, probes, c.coverage, tuple(c.issues))
    return rep


def report_text(rep):
    d = rep.to_dict()
    lines = [f"{d['target']}: dataset {d['dataset']}, split {d['split']}, integrity {d['integrity']['status']}"]
    inv = d["inventory"]
    lines.append(f"files {inv['files']} ({inv['parsed']} parsed), sealed paths skipped {inv['sealed_skipped_count']}")
    for s, v in inv["splits"].items():
        lines.append(f"  {s}: {v['files']} files, {v['captures']} captures, {v['clips']} clips")
    ph = d["probes"]["label_phase"]
    if ph.get("status") == "measured":
        lines.append("label phase: " + ", ".join(f"{p} us R={r['R']:.3f} modal={r['modal_1ms_frac']:.3f}{' LOCKED' if r['locked'] else ''}"
                                                  for p, r in ph["periods"].items() if r["R"] is not None))
    sc = d["probes"]["shortcuts"]
    if sc.get("status") == "measured":
        lines.append("shortcut AUC: " + ", ".join(f"{k}={v['auc']:.3f}" for k, v in sc["features"].items() if v["auc"] is not None))
    cov = d["coverage"]["mode"]
    lines.append(f"coverage: {'full' if cov['full'] else 'fast'} mode, {'complete' if cov['complete'] else 'partial'}, {cov['elapsed_s']} s")
    lines.append("issues: " + ("none" if not d["issues"] else ""))
    lines.extend(f"  [{i['severity']}] {i['check']}: {i['message']}" for i in d["issues"])
    return "\n".join(lines)


def _text(name, out):
    lines = []
    if name == "inspect":
        lines.append(f"{out['path']}: {out['format']} {out['width']}x{out['height']}")
        lines.append(f"events {out['events']} (on {out['on']}, off {out['off']}), duration {out['duration_us']} us, t {out['t_first']}..{out['t_last']}")
        lines.append(f"timestamps {'monotonic' if out['monotonic'] else 'regress %d times' % out['regressions']}; bad polarity {out['bad_polarity']}")
        lines.append(f"{out['window_us']} us windows: {out['windows']}; cells >= 256 events: {out['cells_ge_256']} in {out['windows_with_overflow']} windows; max cell {out['max_cell']}")
    elif name == "audit":
        lines.append(f"{out['path']}: {out['format']} {out['width']}x{out['height']}")
        for k, v in out["probes"].items():
            lines.append(f"[{k}] " + ", ".join(f"{a}={b}" for a, b in v.items()))
        lines.append("findings: " + ("none" if not out["findings"] else ""))
        lines.extend("  - " + f for f in out["findings"])
    else:
        lines.append(f"{'method':<24}{'offline AP':>12}{'clock AP':>12}{'loss':>10}")
        for r in out["methods"]:
            lines.append(f"{r['name']:<24}{r['offline_ap']:>12.4f}{r['clock_ap']:>12.4f}{r['ap_loss']:>10.4f}")
        tau = out["kendall_tau"]
        lines.append(f"Kendall tau vs offline order: {'n/a' if tau is None else f'{tau:.4f}'}; reversals {len(out['reversals'])} of {out['pairs']} pairs")
        lines.extend(f"  {r['clock_ahead']} overtakes {r['offline_ahead']} by {r['clock_gap']:.4f} AP" for r in out["reversals"])
    return "\n".join(lines)


def _guard(path, allow, dataset=None, what="input"):
    why = M.sealed_reason(path, dataset)
    if why and not allow:
        raise SealedSplitError(f"{what} {why}; refusing to read it without --allow-sealed-test")


def run(argv, prog="openevent"):
    if argv[:1] == ["bench"]:
        from ._bench import main
        return main(argv[1:], prog=f"{prog} bench")
    parser = argparse.ArgumentParser(prog=prog)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("inspect", help="summarize a recording")
    a.add_argument("path")
    a.add_argument("--window-us", type=int, default=50_000)
    a.add_argument("--allow-sealed-test", action="store_true")
    a.add_argument("--json", action="store_true")
    b = sub.add_parser("audit", help="run integrity probes on a recording or a dataset folder")
    b.add_argument("path", metavar="TARGET")
    b.add_argument("--dataset")
    b.add_argument("--split")
    b.add_argument("--labels")
    b.add_argument("--window-us", type=int, default=50_000)
    b.add_argument("--strict", action="store_true")
    b.add_argument("--full", action="store_true")
    b.add_argument("--allow-sealed-test", action="store_true")
    b.add_argument("--json", action="store_true")
    c = sub.add_parser("eval-clock", help="score a phase table on the physical clock")
    c.add_argument("scores")
    c.add_argument("--json", action="store_true")
    sub.add_parser("bench", help="physical-clock leaderboard; bench --help lists its options")
    args = parser.parse_args(argv)
    if getattr(args, "window_us", 1) <= 0:
        parser.error("--window-us must be positive")
    if args.command == "audit" and args.dataset is not None and args.dataset.strip().lower() not in M.ALIASES:
        parser.error(f"--dataset must be one of {sorted(M.SPECS)}")
    code = 0
    try:
        if args.command == "inspect":
            _guard(args.path, args.allow_sealed_test)
            out = inspect(args.path, args.window_us, allow_sealed_test=args.allow_sealed_test)
        elif args.command == "audit":
            if args.labels is not None:
                _guard(args.labels, args.allow_sealed_test, M.spec(args.dataset).name if args.dataset else None, what="labels")
            single = os.path.isfile(args.path) and args.dataset is None and args.split is None and not args.full
            if single:
                _guard(args.path, args.allow_sealed_test)
                out = audit(args.path, args.labels, args.window_us, allow_sealed_test=args.allow_sealed_test)
                code = 1 if args.strict and out["findings"] else 0
            else:
                rep = audit_dataset(args.path, dataset=args.dataset, split=args.split, labels=args.labels, strict=args.strict, full=args.full,
                                    allow_sealed_test=args.allow_sealed_test, window_us=args.window_us)
                print(json.dumps(rep.to_dict(), indent=1, default=str) if args.json else report_text(rep))
                return 1 if args.strict and not rep.ok else 0
        else:
            out = eval_clock(args.scores)
    except (ValueError, OSError, KeyError) as e:
        print(f"{prog}: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1, default=str) if args.json else _text(args.command, out))
    return code
