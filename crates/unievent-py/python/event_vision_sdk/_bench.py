import abc
import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

import numpy as np

from . import _coco_ap as C

SCHEMA = 1
QUANTILES = ("p50", "p95", "p99")
TAGS = ("direct_profile_replay", "calibrated_proxy", "unscaled_proxy", "live_measured")
FILTERS = {"gen1": {"skip_ts_us": 500_000, "min_box_diag": 30, "min_box_side": 10},
           "1mpx": {"skip_ts_us": 500_000, "min_box_diag": 60, "min_box_side": 20}}
_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifests")


class BenchError(ValueError):
    pass


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _sha(obj):
    return hashlib.sha256((obj if isinstance(obj, bytes) else _canon(obj).encode())).hexdigest()


def parse_ms(text, name):
    try:
        v = Decimal(str(text).strip()) * 1000
    except InvalidOperation:
        raise BenchError(f"{name} {text!r} is not a number of milliseconds")
    if v != v.to_integral_value():
        raise BenchError(f"{name} {text!r} is not a whole number of microseconds")
    return int(v)


@dataclass(frozen=True)
class Service:
    ms: float
    tag: str
    clipped: int = 0


class ClockProfile(abc.ABC):
    def __init__(self, name, data, digest, calibration=None):
        self.name, self.data, self.digest, self.calibration = name, data, digest, calibration

    def check(self, card, batch, quantile):
        return self.service(card, batch, quantile, None, None, probe=True)

    @abc.abstractmethod
    def service(self, card, q, quantile, events, window_us, wall_ms=None, probe=False):
        pass


class LutClock(ClockProfile):
    def __init__(self, name, data, digest, calibration=None, direct=("rvt-t-1mpx",)):
        super().__init__(name, data, digest, calibration)
        self.direct = tuple(direct)
        qs = data.get("q")
        if not isinstance(qs, dict) or not qs:
            raise BenchError(f"clock {name}: needs a q table")
        for k, v in qs.items():
            if not str(k).isdigit() or int(k) < 1:
                raise BenchError(f"clock {name}: q key {k!r} is not a positive integer")
            vals = [v.get(x) for x in QUANTILES]
            if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in vals) or not vals[0] <= vals[1] <= vals[2]:
                raise BenchError(f"clock {name}: q={k} needs finite positive ordered p50<=p95<=p99, got {vals}")

    def service(self, card, q, quantile, events, window_us, wall_ms=None, probe=False):
        row = self.data["q"].get(str(int(q)))
        if row is None:
            raise BenchError(f"clock {self.name} has no measured batch q={q} (it holds q={sorted(map(int, self.data['q']))}); "
                             "batch sizes are looked up exactly, never interpolated")
        base = float(row[quantile])
        cal = (self.calibration or {}).get("targets", {}).get(card.name)
        if card.name in self.direct and card.precision == self.data.get("precision", card.precision):
            return Service(base, "direct_profile_replay")
        if cal is not None:
            f = cal.get("factor", {}).get(str(int(q)))
            if not isinstance(f, (int, float)) or not math.isfinite(f) or f <= 0:
                raise BenchError(f"--clock-profile names {card.name} but has no positive factor for q={q}")
            return Service(base * float(f), "calibrated_proxy")
        return Service(base, "unscaled_proxy")


class RowClock(ClockProfile):
    def __init__(self, name, data, digest, direct=None):
        super().__init__(name, data, digest)
        self.rows = {}
        for r in data.get("rows", []):
            for k in ("wall_p50_ms", "wall_p95_ms", "wall_p99_ms", "wall_slope_ms_per_mevs", "rate_mevs_p10", "rate_mevs_p50", "rate_mevs_p90"):
                if not isinstance(r.get(k), (int, float)) or not math.isfinite(r[k]):
                    raise BenchError(f"clock {name}: row {r.get('bundle')!r} lacks a finite {k}")
            if not r["rate_mevs_p10"] <= r["rate_mevs_p50"] <= r["rate_mevs_p90"]:
                raise BenchError(f"clock {name}: row {r['bundle']!r} has unordered rate quantiles")
            self.rows[r["bundle"]] = r
        if not self.rows:
            raise BenchError(f"clock {name}: needs rows")
        self.direct_names = None if direct is None else set(direct)

    def row(self, card):
        from openevent.models import info
        if card.bundle in self.rows:
            return self.rows[card.bundle], card.bundle, True
        probe = [card]
        if card.base:
            probe.append(info(card.base))
        for c in probe:
            if c.bundle in self.rows and c is not card:
                return self.rows[c.bundle], c.bundle, False
            stem = c.name.rsplit("-", 1)[0] if c.dataset == "gen1" else None
            if stem:
                for cand in (f"{stem}-1mpx", f"{stem}-1mpx-v2"):
                    if cand in self.rows:
                        return self.rows[cand], cand, False
        return None, None, False

    def service(self, card, q, quantile, events, window_us, wall_ms=None, probe=False):
        if int(q) != 1:
            raise BenchError(f"clock {self.name} holds batch q=1 only; --batch {q} has no measurement")
        r, key, exact = self.row(card)
        if r is None:
            return None
        tag = "direct_profile_replay" if exact and (self.direct_names is None or card.name in self.direct_names) else "unscaled_proxy"
        base = float(r[f"wall_{quantile}_ms"])
        if r.get("precision") not in (None, card.precision) and exact:
            raise BenchError(f"clock {self.name} row {key} was timed in {r['precision']}, the card runs {card.precision}")
        if probe or events is None:
            return Service(base, tag)
        rate = events / window_us
        lo, hi = r["rate_mevs_p10"], r["rate_mevs_p90"]
        clipped = int(rate < lo or rate > hi)
        ms = base + r["wall_slope_ms_per_mevs"] * (min(max(rate, lo), hi) - r["rate_mevs_p50"])
        if not ms > 0:
            raise BenchError(f"clock {self.name}: rate-adjusted service for {card.name} is {ms} ms")
        return Service(ms, tag, clipped)


class LiveClock(ClockProfile):
    def service(self, card, q, quantile, events, window_us, wall_ms=None, probe=False):
        if int(q) != 1:
            raise BenchError("clock live measures one window at a time; use --batch 1")
        if probe:
            return Service(0.0, "live_measured")
        if wall_ms is None or not math.isfinite(wall_ms):
            raise BenchError(f"clock live needs measured step times for {card.name}; the detection cache holds none")
        return Service(float(wall_ms), "live_measured")


def _read_json(path, what):
    try:
        with open(path, "rb") as f:
            raw = f.read()
        return json.loads(raw), hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError) as e:
        raise BenchError(f"cannot read {what} {path}: {e}")


def load_clock(spec, calibration=None):
    if spec in ("jetson25w", "blackwell"):
        data, digest = _read_json(os.path.join(_HERE, f"clock_{spec}.json"), "clock profile")
        if spec == "jetson25w":
            return LutClock(spec, data, digest, calibration)
        return RowClock(spec, data, digest)
    if spec == "live":
        return LiveClock("live", {}, _sha("live"))
    if isinstance(spec, str) and spec.startswith("custom:"):
        data, digest = _read_json(spec[7:], "custom clock")
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise BenchError(f"custom clock {spec[7:]} needs schema_version 1")
        name = f"custom:{data.get('name', os.path.basename(spec[7:]))}"
        if "q" in data:
            return LutClock(name, data, digest, calibration, direct=data.get("direct_models", ()))
        if "rows" in data:
            return RowClock(name, data, digest, direct=data.get("direct_models", ()))
        raise BenchError(f"custom clock {spec[7:]} needs a q table or rows")
    raise BenchError(f"--clock must be jetson25w, blackwell, live or custom:PATH, not {spec!r}")


@dataclass(frozen=True)
class Window:
    camera: int
    seq: int
    close_us: int
    release_us: int
    events: int = 0
    wall_ms: float = None


@dataclass(frozen=True)
class Completion:
    camera: int
    seq: int
    close_us: int
    start_us: int
    finish_us: int
    batch: int
    service_ms: float
    clipped: int = 0


def replay(windows, service, q=1):
    pend = {}
    for w in sorted(windows, key=lambda w: (w.camera, w.seq)):
        pend.setdefault(w.camera, []).append(w)
    head = {c: 0 for c in pend}
    out, free = [], -(1 << 62)
    while True:
        heads = [(pend[c][head[c]].release_us, c, pend[c][head[c]].seq) for c in pend if head[c] < len(pend[c])]
        if not heads:
            return out
        earliest = min(h[0] for h in heads)
        start = max(free, earliest)
        ready = sorted(h for h in heads if h[0] <= start)[:q]
        batch = [pend[c][head[c]] for _, c, _ in ready]
        svc = service(batch)
        fin = start + math.ceil(1000 * svc.ms)
        for w in batch:
            out.append(Completion(w.camera, w.seq, w.close_us, start, fin, len(batch), svc.ms, svc.clipped))
            head[w.camera] += 1
        free = fin


def hold(completions, camera, query_us):
    best = None
    for c in completions:
        if c.camera != camera or c.finish_us > query_us or c.close_us > query_us:
            continue
        if best is None or (c.close_us, c.seq) > (best.close_us, best.seq):
            best = c
    return best


class _Holder:
    def __init__(self, completions):
        self.by = {}
        for c in completions:
            self.by.setdefault(c.camera, []).append(c)
        self.idx = {}
        for cam, cs in self.by.items():
            fin = np.array([c.finish_us for c in cs], np.int64)
            order = np.argsort(fin, kind="stable")
            self.idx[cam] = (fin[order], [cs[i] for i in order])

    def __call__(self, camera, q):
        fin, cs = self.idx.get(camera, (np.zeros(0, np.int64), []))
        n = int(np.searchsorted(fin, q, side="right"))
        best = None
        for c in cs[:n]:
            if c.close_us <= q and (best is None or (c.close_us, c.seq) > (best.close_us, best.seq)):
                best = c
        return best


def _boxes_ok(b, filt):
    if not filt or not len(b):
        return np.ones(len(b), bool)
    w, h = b[:, 2], b[:, 3]
    return (np.sqrt(w * w + h * h) >= filt["min_box_diag"]) & (w >= filt["min_box_side"]) & (h >= filt["min_box_side"])


def _gt_rows(lab, mask):
    sub = lab[mask]
    return np.stack([sub["x"], sub["y"], sub["w"], sub["h"]], 1).astype(np.float64), sub["class_id"].astype(np.int64), sub


def _envelope(t0, b0, t1, b1, q, env):
    nom = b0 if t1 == t0 else b0 + (b1 - b0) * ((q - t0) / (t1 - t0))
    c0, c1, cn = b0[:2] + b0[2:] / 2, b1[:2] + b1[2:] / 2, nom[:2] + nom[2:] / 2
    if env is None:
        inf = np.inf
        return nom, {"cx_lo": -inf, "cx_hi": inf, "cy_lo": -inf, "cy_hi": inf, "w_lo": 0.0, "w_hi": inf, "h_lo": 0.0, "h_hi": inf}, True
    s0, s1 = (q - t0) / 1e6, (t1 - q) / 1e6
    r = env["accel_px_s2"] * s0 * s1 / 2
    g = env["log_size_rate_per_s"]
    lo_sz = np.maximum(b0[2:] * math.exp(-g * s0), b1[2:] * math.exp(-g * s1))
    hi_sz = np.minimum(b0[2:] * math.exp(g * s0), b1[2:] * math.exp(g * s1))
    e = {"cx_lo": cn[0] - r, "cx_hi": cn[0] + r, "cy_lo": cn[1] - r, "cy_hi": cn[1] + r,
         "w_lo": lo_sz[0], "w_hi": hi_sz[0], "h_lo": lo_sz[1], "h_hi": hi_sz[1]}
    inside = (lo_sz[0] <= nom[2] <= hi_sz[0]) and (lo_sz[1] <= nom[3] <= hi_sz[1]) and lo_sz[0] <= hi_sz[0] and lo_sz[1] <= hi_sz[1]
    if not inside:
        e["w_lo"], e["w_hi"] = min(e["w_lo"], nom[2]), max(e["w_hi"], nom[2])
        e["h_lo"], e["h_hi"] = min(e["h_lo"], nom[3]), max(e["h_hi"], nom[3])
    return nom, e, inside


def queries(lab, filt, phase_us=0, cadence_us=None, envelope=None):
    lab = np.asarray(lab)
    ts = np.unique(lab["t"].astype(np.int64))
    skip = filt.get("skip_ts_us", 0) if filt else 0
    if cadence_us:
        qs = np.arange(int(ts[0]) + phase_us, int(ts[-1]) + 1, cadence_us, dtype=np.int64) if len(ts) else np.zeros(0, np.int64)
    else:
        qs = ts + phase_us
    out, unsupported, outside = [], 0, 0
    tracks = None
    for qv in qs.tolist():
        if qv <= skip:
            continue
        hit = lab["t"].astype(np.int64) == qv
        if hit.any():
            gt, cls, _ = _gt_rows(lab, hit)
            keep = _boxes_ok(gt, filt)
            if keep.any():
                out.append({"q": qv, "gt": gt[keep], "gt_cls": cls[keep], "env": None})
            continue
        if tracks is None:
            tracks = {}
            for r in lab:
                tracks.setdefault(int(r["track_id"]), []).append(r)
        prev = ts[ts < qv]
        nxt = ts[ts > qv]
        if not len(prev) or not len(nxt):
            unsupported += 1
            continue
        t0, t1 = int(prev[-1]), int(nxt[0])
        ids0 = {int(r["track_id"]) for r in lab[lab["t"].astype(np.int64) == t0]}
        ids1 = {int(r["track_id"]) for r in lab[lab["t"].astype(np.int64) == t1]}
        if ids0 != ids1:
            unsupported += 1
            continue
        gts, cl, envs = [], [], {k: [] for k in ("cx_lo", "cx_hi", "cy_lo", "cy_hi", "w_lo", "w_hi", "h_lo", "h_hi")}
        for tid in sorted(ids0):
            r0 = next(r for r in tracks[tid] if int(r["t"]) == t0)
            r1 = next(r for r in tracks[tid] if int(r["t"]) == t1)
            if int(r0["class_id"]) != int(r1["class_id"]):
                unsupported += 1
                gts = None
                break
            b0 = np.array([r0["x"], r0["y"], r0["w"], r0["h"]], np.float64)
            b1 = np.array([r1["x"], r1["y"], r1["w"], r1["h"]], np.float64)
            nom, e, ok = _envelope(t0, b0, t1, b1, qv, envelope)
            outside += int(not ok)
            gts.append(nom)
            cl.append(int(r0["class_id"]))
            for k in envs:
                envs[k].append(e[k])
        if gts is None or not gts:
            continue
        gt = np.array(gts)
        keep = _boxes_ok(gt, filt)
        if keep.any():
            out.append({"q": qv, "gt": gt[keep], "gt_cls": np.array(cl)[keep], "env": {k: np.asarray(v, np.float64)[keep] for k, v in envs.items()}})
    return out, unsupported, outside


@dataclass
class ModelRun:
    card: object
    clip_id: str
    dt_us: int
    window_us: int
    rows: list = field(default_factory=list)


def _det_xywh(row, filt):
    b = np.asarray(row["boxes_xyxy"], np.float64).reshape(-1, 4)
    xywh = C.xyxy_to_xywh(b)
    keep = _boxes_ok(xywh, filt)
    return xywh[keep], np.asarray(row["scores"], np.float64)[keep], np.asarray(row["class_ids"], np.int64)[keep]


def _image(img_id, qd, det, filt):
    if det is None:
        d, s, c = np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64)
    else:
        d, s, c = _det_xywh(det, filt)
    im = {"id": img_id, "gt": qd["gt"], "gt_cls": qd["gt_cls"], "dt": d, "scores": s, "dt_cls": c}
    if qd["env"] is not None:
        im["gt_env"] = qd["env"]
    return im


def _live_rows(card, model, rec, n_windows, dt):
    rows = []
    model.reset(start_us=0)
    for k, ev in enumerate(rec.stream(delta_t=dt, start_ts=0, skip_empty=False, layout="soa")):
        if k >= n_windows:
            break
        t0 = time.perf_counter()
        det = model.step(ev, dt)
        ms = (time.perf_counter() - t0) * 1000
        rows.append({"seq": k, "t_end_us": int(det.t_end_us), "dt_us": dt, "window_us": int(det.window_us), "event_count": int(len(ev.t)),
                     "wall_ms": ms, "boxes_xyxy": det.boxes_xyxy.tolist(), "scores": det.scores.tolist(), "class_ids": det.class_ids.tolist()})
    if len(rows) < n_windows:
        for k in range(len(rows), n_windows):
            t0 = time.perf_counter()
            det = model.step({"x": np.zeros(0, np.int64), "y": np.zeros(0, np.int64), "p": np.zeros(0, np.int64), "t": np.zeros(0, np.int64)}, dt)
            ms = (time.perf_counter() - t0) * 1000
            rows.append({"seq": k, "t_end_us": int(det.t_end_us), "dt_us": dt, "window_us": int(det.window_us), "event_count": 0, "wall_ms": ms,
                         "boxes_xyxy": det.boxes_xyxy.tolist(), "scores": det.scores.tolist(), "class_ids": det.class_ids.tolist()})
    return rows


def _model_meta(card):
    return {"model_card_sha256": card.digest, "weights_sha256": card.weights_sha256, "recipe_sha256": _sha(card.to_dict().get("recipe") or {}),
            "dt_us": card.nominal_dt_us, "window_us": card.nominal_window_us, "classes": list(card.classes)}


def _cache_doc(view, man_sha, cards, runs):
    return {"schema_version": SCHEMA, "kind": "openevent.detections", "dataset": view.dataset, "release": getattr(view.manifest, "release", None),
            "split": view.split_name, "clip_manifest_sha256": man_sha, "grid_origin_us": 0,
            "models": {c.name: _model_meta(c) for c in cards},
            "rows": [{"model": r.card.name, "clip_id": r.clip_id, "phase_us": 0, "camera_id": 0, **row} for r in runs for row in r.rows]}


def read_cache(path, cards_by_name, dataset, split, man_sha):
    doc, digest = _read_json(path, "detection cache")
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA or doc.get("kind") != "openevent.detections":
        raise BenchError(f"{path} is not an openevent detection cache v1")
    if doc.get("dataset") != dataset or doc.get("split") != split:
        raise BenchError(f"{path} holds {doc.get('dataset')}/{doc.get('split')}, the run asks for {dataset}/{split}")
    if man_sha is not None and doc.get("clip_manifest_sha256") != man_sha:
        raise BenchError(f"{path} was made on a different clip manifest ({doc.get('clip_manifest_sha256')} vs {man_sha})")
    if doc.get("grid_origin_us") != 0:
        raise BenchError(f"{path} uses grid origin {doc.get('grid_origin_us')}; the bench replays from origin 0")
    from openevent.models import info
    runs = {}
    for name, meta in doc.get("models", {}).items():
        card = info(name)
        want = _model_meta(card)
        for k in ("model_card_sha256", "weights_sha256", "recipe_sha256", "dt_us", "window_us"):
            if meta.get(k) != want[k]:
                raise BenchError(f"{path}: {name} {k} is {meta.get(k)!r}, the installed card says {want[k]!r} (stale cache)")
        cards_by_name.setdefault(card.name, card)
    seen = set()
    for row in doc.get("rows", []):
        key = (row["model"], row["clip_id"], int(row["seq"]))
        if key in seen:
            raise BenchError(f"{path}: duplicate row {key}")
        seen.add(key)
        if row["model"] not in doc.get("models", {}):
            raise BenchError(f"{path}: row names unknown model {row['model']!r}")
        if row.get("phase_us", 0) != 0 or row.get("camera_id", 0) != 0:
            raise BenchError(f"{path}: rows must be recorded on the model grid at phase 0, camera 0")
        card = cards_by_name[row["model"]]
        runs.setdefault((card.name, row["clip_id"]), ModelRun(card, row["clip_id"], card.nominal_dt_us, card.nominal_window_us)).rows.append(row)
    for r in runs.values():
        r.rows.sort(key=lambda x: x["seq"])
        for i, row in enumerate(r.rows):
            if row["seq"] != i or row["t_end_us"] != (i + 1) * r.dt_us:
                raise BenchError(f"{path}: {r.card.name}/{r.clip_id} misses recurrent tick {i} (complete ticks from origin 0 are required)")
    return runs, digest


def _clock_ap_for(cards, runs, cohorts, qsets, clock, q, quantile, phase_us, filt):
    res = {}
    for card in cards:
        imgs_clock, imgs_off, lat, on_time, clipped, backlog, tags = [], [], [], [], 0, 0, set()
        unresolved = None
        for cohort in cohorts:
            K = len(cohort)
            period = card.nominal_dt_us
            offs = [math.floor(i * period / K) for i in range(K)]
            wins, rows_of = [], {}
            for cam, clip in enumerate(cohort):
                run = runs[(card.name, clip)]
                rows_of[cam] = run.rows
                for row in run.rows:
                    close = offs[cam] + int(row["t_end_us"]) - 1
                    wins.append(Window(cam, int(row["seq"]), close, close, int(row["event_count"]), row.get("wall_ms")))

            def svc(batch, card=card):
                s = clock.service(card, len(batch), quantile, batch[0].events if len(batch) == 1 else None,
                                  card.nominal_window_us, batch[0].wall_ms if len(batch) == 1 else None)
                if s is None:
                    raise LookupError
                tags.add(s.tag)
                return s
            try:
                comps = replay(wins, svc, q)
            except LookupError:
                unresolved = f"clock {clock.name} has no row for {card.name} or a same-variant proxy"
                break
            holder = _Holder(comps)
            for c in comps:
                lat.append((c.finish_us - c.close_us) / 1000)
                on_time.append(c.finish_us <= c.close_us + period)
                clipped += c.clipped
            fins = {}
            for c in comps:
                fins.setdefault(c.camera, []).append(c)
            for cam, cs in fins.items():
                cs.sort(key=lambda c: c.seq)
                backlog = max(backlog, max((c.start_us - c.close_us) for c in cs) // max(1, period))
            for cam, clip in enumerate(cohort):
                for qd in qsets[(clip, phase_us)]:
                    img_id = len(imgs_clock)
                    got = holder(cam, offs[cam] + qd["q"])
                    det = rows_of[cam][got.seq] if got is not None else None
                    imgs_clock.append(_image(img_id, qd, det, filt))
                    k_off = qd["q"] // card.nominal_dt_us
                    det_off = rows_of[cam][k_off] if k_off < len(rows_of[cam]) else None
                    imgs_off.append(_image(img_id, {**qd, "env": None}, det_off, filt))
        res[card.name] = {"images_clock": imgs_clock, "images_off": imgs_off, "lat": lat, "on_time": on_time, "clipped": clipped,
                          "backlog_windows": int(backlog), "tags": sorted(tags), "unresolved": unresolved}
    return res


def _gt_digest(imgs):
    h = hashlib.sha256()
    for im in imgs:
        h.update(_canon([im["id"], np.asarray(im["gt"]).round(6).tolist(), np.asarray(im["gt_cls"]).tolist(),
                         None if im.get("gt_env") is None else {k: np.asarray(v).tolist() for k, v in sorted(im["gt_env"].items())}]).encode())
    return h.hexdigest()


def _pct(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.2f}"


def markdown(doc):
    lines = [f"# openevent bench — {doc['provenance']['dataset']}/{doc['provenance']['split']} on clock `{doc['provenance']['clock']['name']}` "
             f"({doc['provenance']['quantile']}, K={doc['provenance']['cameras']}, q={doc['provenance']['batch']})", "",
             "| model | offline AP | clock AP | AP loss | Manski [lo, pt, hi] | width | p50 ms | p99 ms | on-time % | timing | rank |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in doc["models"]:
        iv = m.get("clock_interval")
        man = "—" if iv is None else f"[{_pct(iv['lo'])}, {_pct(iv['pt'])}, {_pct(iv['hi'])}]"
        wid = "—" if iv is None else _pct(iv["width"])
        p50 = "—" if m.get("latency_p50_ms") is None else f"{m['latency_p50_ms']:.2f}"
        p99 = "—" if m.get("latency_p99_ms") is None else f"{m['latency_p99_ms']:.2f}"
        ont = "—" if m.get("on_time") is None else f"{100 * m['on_time']:.1f}"
        rank = "unranked" if not m.get("ranked") else str(m.get("clock_rank"))
        lines.append(f"| {m['name']} | {_pct(m.get('offline_ap'))} | {_pct(m.get('clock_ap'))} | {_pct(m.get('ap_loss'))} | {man} | {wid} | "
                     f"{p50} | {p99} | {ont} | {m.get('timing_provenance') or m.get('unresolved')} | {rank} |")
    s = doc["summary"]
    tau = "—" if s["kendall_tau_b"] is None else f"{s['kendall_tau_b']:.3f}"
    lines += ["", f"Kendall τ_b (offline vs clock order): {tau} · reversals: {len(s['reversals'])} · certified pairs: "
                  f"{s.get('display_certified_pairs', s['certified_pairs'])} of {s['pairs']}"]
    if s.get("certificate_withheld"):
        lines.append(f"- whole-split certificate withheld: {s['unsupported_queries']} queries are unsupported; "
                     f"{s['subset_certified_pairs']} pairs separate on the scored subset only")
    for r in s["reversals"]:
        lines.append(f"- reversal: {r['offline_ahead']} leads offline, {r['clock_ahead']} leads on the clock by {_pct(r['clock_gap'])} AP points")
    cov = doc["coverage"]
    lines += ["", f"Coverage: {cov['clips']} clips, {cov['queries']} scored queries, {cov['unsupported_queries']} unsupported, "
                  f"phases {cov['phases_us']} µs. AP is COCO mAP@[.5:.95] on {doc['provenance']['filter']} filtered boxes; "
                  f"timing tags say where each service time comes from."]
    return "\n".join(lines) + "\n"


def summarize(models, unsupported=0):
    ranked = [m for m in models if m.get("ranked")]
    withheld = bool(unsupported)
    off = [m["offline_ap"] for m in ranked]
    clk = [m["clock_ap"] for m in ranked]
    tau = C.kendall_tau_b(off, clk) if len(ranked) >= 2 else None
    rev, pairs, cert, sub, disp = [], [], 0, 0, 0
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            a, b = ranked[i], ranked[j]
            if (a["offline_ap"] - b["offline_ap"]) * (a["clock_ap"] - b["clock_ap"]) < 0:
                hi_off, lo_off = (a, b) if a["offline_ap"] > b["offline_ap"] else (b, a)
                rev.append({"offline_ahead": hi_off["name"], "clock_ahead": lo_off["name"], "clock_gap": lo_off["clock_ap"] - hi_off["clock_ap"]})
            ia, ib = a.get("_iv"), b.get("_iv")
            same = a.get("gt_digest") == b.get("gt_digest")
            order = C.certified_order(ia, ib, same) if ia and ib else None
            shown = C.certified_order(ia, ib, same, digits=2) if ia and ib else None
            separated = order not in (None, 0)
            whole = separated and not withheld
            sub += int(separated)
            cert += int(whole)
            disp += int(whole and shown not in (None, 0))
            pairs.append({"a": a["name"], "b": b["name"], "gap": C.pair_gap(ia, ib) if ia and ib else None, "certified": whole,
                          "subset_certified": separated, "conditional_on_scored_subset": withheld, "display_certified": whole and shown not in (None, 0),
                          "order": None if order in (None, 0) else (a["name"] if order > 0 else b["name"]), "same_gt_digest": same})
    order = sorted(ranked, key=lambda m: -m["clock_ap"])
    for i, m in enumerate(order):
        m["clock_rank"] = i + 1
    return {"kendall_tau_b": tau, "reversals": rev, "pairs": len(pairs), "certified_pairs": cert, "display_certified_pairs": disp,
            "subset_certified_pairs": sub, "unsupported_queries": int(unsupported), "certificate_withheld": withheld}, pairs


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 22), b""):
            h.update(part)
    return h.hexdigest()


def _verify_scored(view, sel):
    pins = {}
    if view.manifest is not None:
        for e in view.manifest.entries:
            if e.sha256:
                pins[e.logical_path.split("/")[-1]] = e.sha256
    rows, bad, pinned = [], [], 0
    for i in sel:
        c = view.clips[i]
        for ref in (c.event_ref, c.label_ref):
            if not isinstance(ref, (str, os.PathLike)):
                continue
            name = os.path.basename(os.fspath(ref))
            got = _file_sha(ref)
            want = pins.get(name)
            pinned += int(want is not None)
            if want is not None and got != want:
                bad.append(name)
            rows.append([c.clip_id, name, got])
    if bad:
        raise BenchError(f"{len(bad)} scored files differ from their pinned SHA-256 ({bad[:3]}); nothing was scored")
    rows.sort()
    return {"digest": _sha(rows), "files": len(rows), "pinned": pinned}


def _scores_doc(path):
    doc, digest = _read_json(path, "score table")
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA or doc.get("kind") != "openevent.scores":
        raise BenchError(f"{path} is not an openevent score table v1 (kind openevent.scores)")
    for k in ("run_key", "clock_sha256", "schedule", "methods"):
        if k not in doc:
            raise BenchError(f"{path} lacks {k}; a score table must carry its schedule and clock digests")
    models = []
    for m in doc["methods"]:
        for k in ("name", "offline_ap", "clock_ap"):
            if k not in m:
                raise BenchError(f"{path}: a method lacks {k}")
        if not (0 <= m["offline_ap"] <= 1 and 0 <= m["clock_ap"] <= 1):
            raise BenchError(f"{path}: {m['name']} AP must lie in [0, 1]")
        models.append({"name": m["name"], "offline_ap": float(m["offline_ap"]), "clock_ap": float(m["clock_ap"]),
                       "ap_loss": float(m["offline_ap"]) - float(m["clock_ap"]), "clock_interval": None, "timing_provenance": "report_only",
                       "ranked": True, "report_only": True})
    return doc, digest, models


def _parser(prog):
    p = argparse.ArgumentParser(prog=prog, description="Score detectors on a modeled physical clock: replay causal windows through one FCFS "
                                "accelerator, hold the latest finished result at each annotation time, and report offline AP, clock AP and "
                                "conservative Manski bounds as JSON and a Markdown leaderboard.")
    p.add_argument("--model", help="comma-separated model names from openevent.models.list()")
    p.add_argument("--dataset", help="dataset name (gen1, 1mpx) or a local folder")
    p.add_argument("--split", help="split name, for example val30")
    p.add_argument("--clock", help="jetson25w, blackwell, live or custom:PATH")
    p.add_argument("--cameras", type=int, default=1, help="cameras sharing the accelerator (distinct clips, staggered offsets)")
    p.add_argument("--batch", type=int, default=1, help="largest batch q the accelerator takes from ready cameras")
    p.add_argument("--cadence-ms", help="query every MS milliseconds instead of at annotation times")
    p.add_argument("--phase-shifts", default="0", help="comma-separated query offsets in ms, scored separately")
    p.add_argument("--max-clips", type=int, help="score the first N clips of the sorted pinned split")
    p.add_argument("--quantile", default="p50", choices=QUANTILES, help="service-time quantile of the clock profile")
    p.add_argument("--bundle-root", help="folder holding model bundles")
    p.add_argument("--device", default="cpu", help="cpu or cuda for live inference")
    p.add_argument("--detections", help="JSON v1 detection cache to replay instead of running models")
    p.add_argument("--save-detections", help="write the detections of a live run as a JSON v1 cache")
    p.add_argument("--scores", help="report-only score table (openevent.scores v1)")
    p.add_argument("--clock-profile", help="JSON calibration scaling the jetson25w table to named models")
    p.add_argument("--motion-envelope", help="JSON motion bound for off-annotation queries")
    p.add_argument("--allow-sealed-test", action="store_true", help="permit a sealed official test split (final evaluation only)")
    p.add_argument("--out-json", help="write the result JSON here")
    p.add_argument("--out-md", help="write the Markdown leaderboard here")
    p.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    return p


def _emit(doc, a):
    md = markdown(doc)
    doc = {k: v for k, v in doc.items() if k != "summary"} | {"summary": doc["summary"]}
    if a.out_json:
        with open(a.out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=1, sort_keys=False, default=str)
            f.write("\n")
    if a.out_md:
        with open(a.out_md, "w", encoding="utf-8", newline="\n") as f:
            f.write(md)
    sys.stdout.write(json.dumps(doc, indent=1, default=str) + "\n" if a.json else md)


def _envelope_file(path):
    if path is None:
        return None, None
    env, digest = _read_json(path, "motion envelope")
    kind = env.get("kind")
    if kind not in ("hard_kinematic_certificate", "empirical_p90_sensitivity"):
        raise BenchError(f"{path}: kind must be hard_kinematic_certificate or empirical_p90_sensitivity")
    for k in ("accel_px_s2", "log_size_rate_per_s"):
        if not isinstance(env.get(k), (int, float)) or not math.isfinite(env[k]) or env[k] < 0:
            raise BenchError(f"{path}: {k} must be a finite non-negative number")
    return env, digest


def run(argv=None, prog="openevent bench"):
    p = _parser(prog)
    a = p.parse_args(argv)
    try:
        return _run(a, p)
    except BenchError as e:
        p.exit(2, f"{prog}: error: {e}\n")


def _run(a, p):
    from ._audit import SealedSplitError
    if a.scores:
        if a.model or a.detections or a.dataset:
            raise BenchError("--scores is report-only and takes no --model, --dataset or --detections")
        sdoc, sdig, models = _scores_doc(a.scores)
        summary, pairs = summarize(models)
        doc = {"schema_version": SCHEMA, "run_key": sdoc["run_key"], "provenance": {"input": "scores", "scores_sha256": sdig, "dataset": sdoc.get("dataset", "?"),
               "split": sdoc.get("split", "?"), "clock": {"name": sdoc.get("clock", "?"), "sha256": sdoc["clock_sha256"]}, "quantile": sdoc.get("quantile", "?"),
               "cameras": sdoc.get("cameras", "?"), "batch": sdoc.get("batch", "?"), "filter": sdoc.get("filter"), "report_only": True},
               "audit": None, "coverage": {"clips": None, "queries": None, "unsupported_queries": None, "phases_us": sdoc.get("schedule")},
               "models": models, "pairs": pairs, "summary": summary}
        _emit(doc, a)
        return 0
    if not a.clock:
        raise BenchError("--clock is required")
    if not a.dataset:
        raise BenchError("--dataset is required (it supplies the ground truth)")
    if not a.model and not a.detections:
        raise BenchError("give --model to run detectors live, or --detections to replay a cache")
    if a.cameras < 1 or a.batch < 1:
        raise BenchError("--cameras and --batch must be positive")
    if a.max_clips is not None and a.max_clips < 1:
        raise BenchError("--max-clips must be positive")
    if a.clock_profile and a.clock != "jetson25w" and not a.clock.startswith("custom:"):
        raise BenchError("--clock-profile scales a q table; use it with jetson25w or custom:PATH")
    if a.batch > a.cameras:
        raise BenchError(f"--batch {a.batch} exceeds --cameras {a.cameras}; at most one window per camera joins a batch")
    phases = [parse_ms(x, "--phase-shifts") for x in str(a.phase_shifts).split(",") if x.strip()]
    if not phases or len(set(phases)) != len(phases):
        raise BenchError("--phase-shifts needs distinct values")
    cadence = parse_ms(a.cadence_ms, "--cadence-ms") if a.cadence_ms else None
    if cadence is not None and cadence <= 0:
        raise BenchError("--cadence-ms must be positive")
    calib = _read_json(a.clock_profile, "clock calibration")[0] if a.clock_profile else None
    clock = load_clock(a.clock, calib)
    envelope, env_digest = _envelope_file(a.motion_envelope)
    from openevent.models import info
    cards = []
    for n in (a.model.split(",") if a.model else []):
        try:
            c = info(n.strip())
        except (KeyError, ValueError, TypeError) as e:
            raise BenchError(str(e).strip("'\""))
        if c.name not in [x.name for x in cards]:
            cards.append(c)
    from . import _dataset_hub as H
    from . import _manifests as M
    ds_arg = a.dataset
    root = None
    if os.path.isdir(os.path.expanduser(ds_arg)):
        root = ds_arg
        names = {c.dataset for c in cards}
        if len(names) != 1:
            raise BenchError("--dataset is a folder; the models must share one dataset so its name is known")
        ds_name = names.pop()
    else:
        try:
            ds_name = M.spec(ds_arg).name
        except KeyError as e:
            raise BenchError(str(e).strip("'\""))
    if ds_name not in FILTERS:
        raise BenchError(f"bench scores gen1 and 1mpx detection labels; {ds_name} has no detection protocol here")
    spec = M.spec(ds_name)
    split = a.split
    if not split:
        raise BenchError(f"--split is required ({ds_name} has {sorted(spec.splits)})")
    if split not in spec.splits:
        raise BenchError(f"{ds_name} has splits {sorted(spec.splits)}, not {split!r}")
    for c in cards:
        if c.dataset != ds_name:
            raise BenchError(f"{c.name} detects {c.dataset} classes {list(c.classes)}; the dataset is {ds_name}")
        if not c.available:
            raise BenchError(f"{c.name} has no released weights pinned yet")
    if split in spec.sealed_splits and not a.allow_sealed_test:
        raise BenchError(f"{ds_name} split {split!r} is the sealed official test split; pass --allow-sealed-test only for a final evaluation")
    if a.clock == "live" and a.detections is None and a.device not in ("cpu", "cuda") and not str(a.device).startswith("cuda:"):
        raise BenchError("--device must be cpu or cuda")
    for c in cards:
        clock.check(c, a.batch, a.quantile)
    try:
        view = H.load(ds_name, split, root=root, audit=True, strict=False, allow_sealed_test=a.allow_sealed_test)
    except SealedSplitError as e:
        raise BenchError(str(e))
    except (FileNotFoundError, ValueError) as e:
        raise BenchError(f"{e}")
    if view.sealed:
        raise BenchError(f"{ds_name}/{split} is sealed")
    if view.audit_report is not None and not view.audit_report.ok:
        raise BenchError(f"{ds_name}/{split} failed its audit; nothing was scored: " + "; ".join(i["message"] for i in view.audit_report.errors))
    clips_all = sorted(range(len(view)), key=lambda i: view.clips[i].clip_id)
    sel = clips_all[: a.max_clips] if a.max_clips else clips_all
    if len(sel) < a.cameras:
        raise BenchError(f"--cameras {a.cameras} needs {a.cameras} distinct clips; the selection holds {len(sel)}")
    sel = sel[: len(sel) - len(sel) % a.cameras]
    man_sha = view.manifest.capture_sha256 if view.manifest is not None else None
    data_sha = _verify_scored(view, sel)
    filt = FILTERS[ds_name]
    qsets = {}
    unsupported = {ph: 0 for ph in phases}
    outside = {ph: 0 for ph in phases}
    for i in sel:
        cid = view.clips[i].clip_id
        lab = view.labels(i)
        if lab is None:
            raise BenchError(f"{cid} has no label file")
        for ph in phases:
            qs, uns, out = queries(lab, filt, ph, cadence, envelope)
            qsets[(cid, ph)] = qs
            unsupported[ph] += uns
            outside[ph] += out
    clip_ids = [view.clips[i].clip_id for i in sel]
    cohorts = [clip_ids[j: j + a.cameras] for j in range(0, len(clip_ids), a.cameras)]
    runs, cache_digest = {}, None
    if a.detections:
        by = {c.name: c for c in cards}
        runs, cache_digest = read_cache(a.detections, by, ds_name, split, man_sha)
        if not cards:
            cards = [by[n] for n in sorted(by)]
        for c in cards:
            for cid in clip_ids:
                if (c.name, cid) not in runs:
                    raise BenchError(f"{a.detections} has no rows for {c.name} on {cid}")
                need = max([qd["q"] for ph in phases for qd in qsets[(cid, ph)]] + [0]) // c.nominal_dt_us + 1
                if len(runs[(c.name, cid)].rows) < need:
                    raise BenchError(f"{a.detections}: {c.name}/{cid} stops at tick {len(runs[(c.name, cid)].rows)}, queries need {need}")
    else:
        from openevent.models import load
        for c in cards:
            model = load(c.name, bundle_root=a.bundle_root, device=a.device)
            for i in sel:
                cid = view.clips[i].clip_id
                need = max([qd["q"] for ph in phases for qd in qsets[(cid, ph)]] + [0]) // c.nominal_dt_us + 1
                run_ = ModelRun(c, cid, c.nominal_dt_us, c.nominal_window_us)
                run_.rows = _live_rows(c, model, view.open(i), need, c.nominal_dt_us)
                runs[(c.name, cid)] = run_
            del model
        if a.save_detections:
            with open(a.save_detections, "w", encoding="utf-8", newline="\n") as f:
                json.dump(_cache_doc(view, man_sha, cards, list(runs.values())), f, separators=(",", ":"))
    if a.clock == "live" and a.detections and any(r.get("wall_ms") is None for run_ in runs.values() for r in run_.rows):
        raise BenchError("clock live needs measured step times; this cache holds none")
    models = []
    per_phase = {}
    for ph in phases:
        per_phase[ph] = _clock_ap_for(cards, runs, cohorts, qsets, clock, a.batch, a.quantile, ph, filt)
    kind = "exact" if envelope is None else envelope["kind"]
    for c in cards:
        rows = [per_phase[ph][c.name] for ph in phases]
        unresolved = next((r["unresolved"] for r in rows if r["unresolved"]), None)
        m = {"name": c.name, "card_sha256": c.digest, "weights_sha256": c.weights_sha256, "precision": c.precision, "dt_us": c.nominal_dt_us,
             "window_us": c.nominal_window_us, "unresolved": unresolved}
        if unresolved:
            m.update({"offline_ap": None, "clock_ap": None, "ap_loss": None, "clock_interval": None, "phases": [], "ranked": False,
                      "timing_provenance": None})
            models.append(m)
            continue
        ph_rows, ivs, offs = [], [], []
        classes = list(range(len(c.classes)))
        for ph, r in zip(phases, rows):
            if not r["images_clock"]:
                ph_rows.append({"phase_us": ph, "status": "unsupported", "unsupported_queries": unsupported[ph],
                                "reason": "no query at this phase has exact labels or bracketing same-track labels to bound the ground truth"})
                continue
            exact = all(im.get("gt_env") is None for im in r["images_clock"])
            cert = exact or (envelope is not None and kind == "hard_kinematic_certificate" and outside[ph] == 0 and unsupported[ph] == 0)
            ek = "exact" if exact else (kind if envelope is not None else "unbounded_widened")
            off = C.summarize(r["images_off"], classes)
            iv = C.summarize(r["images_clock"], classes, envelope_kind=ek, certifiable=cert, unsupported=unsupported[ph])
            ivs.append(iv)
            offs.append(off.pt)
            ph_rows.append({"phase_us": ph, "status": "scored", "offline_ap": off.pt, "clock": iv.to_dict(), "gt_digest": _gt_digest(r["images_clock"])})
        r0 = rows[0]
        lat = np.asarray(r0["lat"], np.float64)
        ont = np.asarray(r0["on_time"], bool)
        tags = sorted({t for r in rows for t in r["tags"]})
        m.update({"phases": ph_rows, "latency_p50_ms": float(np.percentile(lat, 50)) if lat.size else None,
                  "latency_p99_ms": float(np.percentile(lat, 99)) if lat.size else None, "on_time": float(ont.mean()) if ont.size else None,
                  "windows": int(lat.size), "rate_clipped_windows": int(r0["clipped"]), "backlog_windows_max": int(r0["backlog_windows"]),
                  "timing_provenance": "+".join(tags) if tags else None, "service_quantile": a.quantile})
        if not ivs:
            m.update({"offline_ap": None, "clock_ap": None, "ap_loss": None, "clock_interval": None, "ranked": False,
                      "unresolved": "no phase could be scored"})
            models.append(m)
            continue
        iv0 = C.APInterval(float(np.mean([v.lo for v in ivs])), float(np.mean([v.pt for v in ivs])), float(np.mean([v.hi for v in ivs])),
                           all(v.certifiable for v in ivs), "+".join(sorted({v.envelope_kind for v in ivs})), sum(v.images for v in ivs),
                           sum(v.gt for v in ivs), sum(v.unsupported_queries for v in ivs))
        m.update({"offline_ap": float(np.mean(offs)), "clock_ap": iv0.pt, "ap_loss": float(np.mean(offs)) - iv0.pt, "clock_interval": iv0.to_dict(),
                  "_iv": iv0, "gt_digest": _sha([p.get("gt_digest") for p in ph_rows]), "ranked": True})
        models.append(m)
    summary, pairs = summarize(models, sum(unsupported.values()))
    for m in models:
        m.pop("_iv", None)
    audit = None if view.audit_report is None else {"status": view.audit_report.integrity.get("status"), "ok": view.audit_report.ok,
                                                    "issues": [i for i in view.audit_report.issues]}
    nq = sum(len(qsets[(cid, ph)]) for cid in clip_ids for ph in phases)
    pinned = sorted(view.manifest.clips) if view.manifest is not None and view.manifest.entries else None
    cfg = {"models": sorted(c.name for c in cards), "dataset": ds_name, "split": split, "clock": clock.name, "clock_sha256": clock.digest,
           "calibration_sha256": _sha(calib) if calib else None, "cameras": a.cameras, "batch": a.batch, "quantile": a.quantile, "phases_us": phases,
           "cadence_us": cadence, "clips": clip_ids, "camera_offsets": {c.name: [math.floor(i * c.nominal_dt_us / a.cameras) for i in range(a.cameras)] for c in cards},
           "manifest_sha256": man_sha, "data_sha256": data_sha["digest"], "envelope_sha256": env_digest, "filter": filt}
    from . import __version__
    doc = {"schema_version": SCHEMA, "run_key": _sha(cfg),
           "provenance": {"input": "detections" if a.detections else "live", "detections_sha256": cache_digest, "openevent_version": __version__,
                          "dataset": ds_name, "split": split, "release": getattr(view.manifest, "release", None), "manifest_sha256": man_sha,
                          "data_sha256": data_sha["digest"], "data_files": data_sha["files"], "data_pinned_files": data_sha["pinned"],
                          "clock": {"name": clock.name, "sha256": clock.digest, "receipt_sha256": clock.data.get("receipt_sha256"),
                                    "device": clock.data.get("device"), "scope": clock.data.get("scope")},
                          "calibration_sha256": cfg["calibration_sha256"], "quantile": a.quantile, "cameras": a.cameras, "batch": a.batch,
                          "camera_offsets_us": cfg["camera_offsets"], "phases_us": phases, "cadence_us": cadence, "filter": filt,
                          "envelope": envelope, "grid_origin_us": 0, "device": a.device if not a.detections else None,
                          "protocol": "windows [E-w,E) close at E-1; a query at Q holds the latest same-camera completion with finish<=Q and close<=Q; "
                                      "ties publish completions first; a cold miss holds no boxes"},
           "audit": audit,
           "coverage": {"clips": len(clip_ids), "cohorts": len(cohorts), "queries": nq, "unsupported_queries": sum(unsupported.values()),
                        "unsupported_by_phase_us": {str(k): v for k, v in unsupported.items()}, "nominal_outside_envelope": sum(outside.values()), "phases_us": phases,
                        "expected_clips": len(pinned) if pinned else None, "complete_split": bool(pinned) and sorted(clip_ids) == pinned},
           "models": models, "pairs": pairs, "summary": summary}
    _emit(doc, a)
    return 0


def main(argv=None, prog="openevent bench"):
    return run(argv, prog)
