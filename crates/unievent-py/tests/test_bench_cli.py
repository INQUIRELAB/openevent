import io
import contextlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from event_vision_sdk import _bench as B
from event_vision_sdk import _coco_ap as C

BUNDLES = os.path.expanduser(os.environ.get("OPENEVENT_TEST_BUNDLES", "~/.cache/openevent/test/bundles"))
GEN1_RAW = os.path.expanduser(os.environ.get("OPENEVENT_TEST_GEN1_RAW", "~/.cache/openevent/test/gen1"))
need_real = pytest.mark.skipif(not (os.path.isdir(BUNDLES) and os.path.isdir(os.path.join(GEN1_RAW, "train"))), reason="set OPENEVENT_TEST_* to run external-dataset tests")


def _svc(ms):
    return lambda batch: B.Service(ms, "unscaled_proxy")


def _wins(cam, n, period, off=0):
    return [B.Window(cam, k, off + (k + 1) * period - 1, off + (k + 1) * period - 1) for k in range(n)]


def test_replay_idle_device_starts_at_release():
    out = B.replay(_wins(0, 3, 50_000), _svc(10.0))
    assert [(c.start_us, c.finish_us) for c in out] == [(49_999, 59_999), (99_999, 109_999), (149_999, 159_999)]


def test_replay_backlog_queues_behind_finish():
    out = B.replay(_wins(0, 3, 50_000), _svc(70.0))
    assert [(c.start_us, c.finish_us) for c in out] == [(49_999, 119_999), (119_999, 189_999), (189_999, 259_999)]


def test_replay_ceil_of_fractional_service():
    out = B.replay(_wins(0, 1, 50_000), _svc(11.7955))
    assert out[0].finish_us == 49_999 + 11_796


def test_replay_sparse_batch_never_waits_to_fill():
    w = _wins(0, 2, 50_000) + _wins(1, 2, 50_000, off=25_000)
    out = sorted(B.replay(w, _svc(5.0), q=2), key=lambda c: (c.start_us, c.camera))
    assert all(c.batch == 1 for c in out)
    assert [(c.camera, c.start_us) for c in out] == [(0, 49_999), (1, 74_999), (0, 99_999), (1, 124_999)]


def test_replay_batches_ready_cameras_oldest_first():
    w = _wins(0, 1, 50_000) + _wins(1, 1, 50_000) + _wins(2, 1, 50_000)
    out = B.replay(w, lambda b: B.Service({1: 10.0, 2: 16.0}[len(b)], "unscaled_proxy"), q=2)
    first = [c for c in out if c.start_us == 49_999]
    assert sorted(c.camera for c in first) == [0, 1] and all(c.batch == 2 for c in first)
    third = [c for c in out if c.camera == 2][0]
    assert third.start_us == first[0].finish_us and third.batch == 1


def test_hold_ties_publish_before_query_and_cold_miss():
    out = B.replay(_wins(0, 2, 50_000), _svc(10.0))
    assert B.hold(out, 0, 59_998) is None
    assert B.hold(out, 0, 59_999).seq == 0
    assert B.hold(out, 0, 109_998).seq == 0 and B.hold(out, 0, 109_999).seq == 1
    assert B.hold(out, 1, 10 ** 9) is None
    h = B._Holder(out)
    for q in (0, 59_998, 59_999, 100_000, 109_999, 10 ** 7):
        a, b = h(0, q), B.hold(out, 0, q)
        assert (a is None and b is None) or a.seq == b.seq


def test_parse_ms_is_exact():
    assert B.parse_ms("12.5", "x") == 12_500
    assert B.parse_ms("0.001", "x") == 1
    with pytest.raises(B.BenchError):
        B.parse_ms("0.0005", "x")


def test_clock_profiles_embedded_exactly():
    j = B.load_clock("jetson25w")
    assert j.data["q"]["1"] == {"p50": 11.7955, "p95": 12.1618, "p99": 12.2325}
    assert j.data["q"]["2"]["p99"] == 22.6904 and set(j.data["q"]) == {str(i) for i in range(1, 10)}
    import openevent as oe
    t1 = oe.models.info("rvt-t-1mpx")
    s = oe.models.info("rvt-s")
    assert j.service(t1, 1, "p50", None, None).tag == "direct_profile_replay"
    assert j.service(s, 3, "p50", None, None) == B.Service(24.0589, "unscaled_proxy")
    with pytest.raises(B.BenchError):
        j.service(s, 10, "p50", None, None)
    cal = B.load_clock("jetson25w", {"targets": {"rvt-s-gen1": {"factor": {"1": 1.5}}}})
    assert cal.service(s, 1, "p50", None, None) == B.Service(11.7955 * 1.5, "calibrated_proxy")
    with pytest.raises(B.BenchError):
        cal.service(s, 2, "p50", None, None)
    b = B.load_clock("blackwell")
    assert len(b.rows) == 12
    ev = oe.models.info("evrtdetr")
    r = b.rows["evrtdetr-r50-gen1"]
    d = b.service(ev, 1, "p50", None, None, probe=True)
    assert d.tag == "direct_profile_replay" and d.ms == r["wall_p50_ms"]
    mid = b.service(ev, 1, "p50", int(r["rate_mevs_p50"] * 50_000), 50_000)
    assert mid.ms == pytest.approx(r["wall_p50_ms"], abs=1e-9) and mid.clipped == 0
    hi = b.service(ev, 1, "p50", int(r["rate_mevs_max"] * 50_000) + 10 ** 6, 50_000)
    assert hi.clipped == 1 and hi.ms == pytest.approx(r["wall_p50_ms"] + r["wall_slope_ms_per_mevs"] * (r["rate_mevs_p90"] - r["rate_mevs_p50"]))
    assert b.service(s, 1, "p50", None, None, probe=True).tag == "unscaled_proxy"
    assert b.service(oe.models.info("openevent-anytime"), 1, "p99", None, None, probe=True).tag == "unscaled_proxy"
    assert b.service(oe.models.info("reyolov8n"), 1, "p50", None, None, probe=True) is None
    with pytest.raises(B.BenchError):
        b.service(ev, 2, "p50", None, None)


def test_custom_clock_validation(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": 1, "q": {"1": {"p50": 5, "p95": 4, "p99": 6}}}))
    with pytest.raises(B.BenchError):
        B.load_clock(f"custom:{bad}")
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"schema_version": 1, "name": "lab", "q": {"1": {"p50": 5, "p95": 6, "p99": 7}}, "direct_models": ["rvt-s-gen1"]}))
    import openevent as oe
    c = B.load_clock(f"custom:{good}")
    assert c.service(oe.models.info("rvt-s"), 1, "p95", None, None) == B.Service(6, "direct_profile_replay")
    with pytest.raises(B.BenchError):
        B.load_clock("sundial")


def _pycoco(images, classes):
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = {"images": [{"id": im["id"]} for im in images], "categories": [{"id": c} for c in classes], "annotations": []}
    dts = []
    for im in images:
        for b, c in zip(np.asarray(im["gt"]).reshape(-1, 4), im["gt_cls"]):
            gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": im["id"], "category_id": int(c), "bbox": [float(x) for x in b],
                                      "area": float(b[2] * b[3]), "iscrowd": 0})
        for b, c, s in zip(np.asarray(im["dt"]).reshape(-1, 4), im["dt_cls"], im["scores"]):
            dts.append({"image_id": im["id"], "category_id": int(c), "bbox": [float(x) for x in b], "score": float(s)})
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = gt
        g.createIndex()
        e = COCOeval(g, g.loadRes(dts) if dts else COCO(), "bbox")
        e.params.imgIds = sorted(im["id"] for im in images)
        e.evaluate()
        e.accumulate()
        e.summarize()
    return e.eval["precision"][:, :, :, 0, 2], e.stats[0]


def _witness(bits):
    ims = []
    for i in range(1, 21):
        dt = [[0 if bits[i - 1] == "1" else 4, 0, 2, 2]] if i <= 8 else []
        ims.append({"id": i, "gt": [[0, 0, 2, 2]], "gt_cls": [1], "dt": dt, "dt_cls": [1] * len(dt), "scores": [1 - i / 20] * len(dt)})
    return ims


def test_binary64_reversal_witness():
    a, b = C.summarize(_witness("01111111"), [1]), C.summarize(_witness("11111100"), [1])
    assert round(a.pt, 8) == 0.30321782 and round(b.pt, 8) == 0.30693069 and a.pt < b.pt
    assert a.lo == a.pt == a.hi and b.lo == b.pt == b.hi
    assert C.certified_order(b, a) == 1
    _, ra = _pycoco(_witness("01111111"), [1])
    _, rb = _pycoco(_witness("11111100"), [1])
    assert a.pt == ra and b.pt == rb


def _rand_images(rng, n_img, max_d=8, classes=(1, 2)):
    ims = []
    for i in range(n_img):
        ng, nd = int(rng.integers(0, 5)), int(rng.integers(0, max_d))
        gt = np.c_[rng.integers(0, 50, (ng, 2)), rng.integers(1, 30, (ng, 2))].astype(float)
        dt = np.c_[rng.integers(0, 50, (nd, 2)), rng.integers(1, 30, (nd, 2))].astype(float)
        k = min(nd, ng)
        if k and rng.random() < 0.5:
            dt[:k] = gt[:k] + rng.integers(-2, 3, (k, 4)) * 0.5
            dt[:, 2:] = np.maximum(dt[:, 2:], 1)
        sc = rng.choice([0.1, 0.5, 0.9], nd) if rng.random() < 0.5 else rng.random(nd)
        ims.append({"id": i + 1, "gt": gt, "gt_cls": rng.choice(classes, ng), "dt": dt, "dt_cls": rng.choice(classes, nd), "scores": sc})
    return ims


def test_coco_parity_with_pycocotools_full_precision_array():
    rng = np.random.default_rng(3)
    for trial in range(120):
        ims = _rand_images(rng, int(rng.integers(1, 6)), max_d=130 if trial % 10 == 0 else 8)
        p, lo, hi = C.evaluate(ims, [1, 2])
        rp, stat = _pycoco(ims, [1, 2])
        assert np.array_equal(p, rp), trial
        assert np.array_equal(lo, p) and np.array_equal(hi, p)
        m = C.summarize(ims, [1, 2]).pt
        assert m == stat or (np.isnan(m) and stat == -1)


def test_near_one_iou_and_cap():
    ims = [{"id": 1, "gt": [[0, 0, 10, 10]], "gt_cls": [1], "dt": [[0, 0, 10, 10 + 1e-12]], "dt_cls": [1], "scores": [0.9]}]
    p, _, _ = C.evaluate(ims, [1])
    rp, _ = _pycoco(ims, [1])
    assert np.array_equal(p, rp)
    many = [{"id": 1, "gt": [[0, 0, 10, 10]], "gt_cls": [1], "dt": [[50, 50, 5, 5]] * 100 + [[0, 0, 10, 10]], "dt_cls": [1] * 101,
             "scores": [0.9] * 100 + [0.1]}]
    assert C.summarize(many, [1]).pt == 0.0


def _realize(env, rng, corner=None):
    n = len(env["cx_lo"])
    pick = (lambda lo, hi: np.where(rng.random(n) < 0.5, lo, hi)) if corner else (lambda lo, hi: lo + (hi - lo) * rng.random(n))
    cx, cy = pick(env["cx_lo"], env["cx_hi"]), pick(env["cy_lo"], env["cy_hi"])
    w, h = pick(env["w_lo"], env["w_hi"]), pick(env["h_lo"], env["h_hi"])
    return np.c_[cx - w / 2, cy - h / 2, w, h]


def test_manski_outer_interval_contains_every_realization():
    rng = np.random.default_rng(11)
    for trial in range(40):
        ims = _rand_images(rng, int(rng.integers(1, 4)), max_d=6)
        for im in ims:
            g = np.asarray(im["gt"], float).reshape(-1, 4)
            c = g[:, :2] + g[:, 2:] / 2
            r = rng.uniform(0, 3, len(g))
            s = rng.uniform(0, 0.15, len(g))
            im["gt_env"] = {"cx_lo": c[:, 0] - r, "cx_hi": c[:, 0] + r, "cy_lo": c[:, 1] - r, "cy_hi": c[:, 1] + r,
                            "w_lo": g[:, 2] * (1 - s), "w_hi": g[:, 2] * (1 + s), "h_lo": g[:, 3] * (1 - s), "h_hi": g[:, 3] * (1 + s)}
        iv = C.summarize(ims, [1, 2], envelope_kind="hard_kinematic_certificate")
        assert iv.lo <= iv.pt <= iv.hi or (np.isnan(iv.pt))
        for k in range(30):
            real = [{**{x: y for x, y in im.items() if x != "gt_env"}, "gt": _realize(im["gt_env"], rng, corner=k % 2)} for im in ims]
            ap = C.summarize(real, [1, 2]).pt
            if not np.isnan(ap):
                assert iv.lo - 1e-12 <= ap <= iv.hi + 1e-12, (trial, k, iv, ap)


def test_interval_iou_is_outward_and_unbounded_widens():
    d = np.array([[0.0, 0.0, 10.0, 10.0]])
    env = {k: np.array([v]) for k, v in dict(cx_lo=5.0, cx_hi=5.0, cy_lo=5.0, cy_hi=5.0, w_lo=10.0, w_hi=10.0, h_lo=10.0, h_hi=10.0).items()}
    lo, hi = C.interval_iou(d, env)
    assert lo[0, 0] < 1.0 <= hi[0, 0] + 1e-15 and lo[0, 0] > 1 - 1e-12
    inf = {k: np.array([v]) for k, v in dict(cx_lo=-np.inf, cx_hi=np.inf, cy_lo=-np.inf, cy_hi=np.inf, w_lo=0.0, w_hi=np.inf, h_lo=0.0, h_hi=np.inf).items()}
    lo, hi = C.interval_iou(d, inf)
    assert lo[0, 0] == 0.0 and hi[0, 0] == 1.0


def test_equal_or_overlapping_intervals_never_certify():
    a = C.APInterval(0.4, 0.45, 0.5, True, "hard_kinematic_certificate", 1, 1)
    b = C.APInterval(0.5, 0.55, 0.6, True, "hard_kinematic_certificate", 1, 1)
    assert C.certified_order(a, b) == 0
    assert C.certified_order(C.APInterval(0.61, 0.7, 0.8, True, "x", 1, 1), b) == 1
    assert C.certified_order(C.APInterval(0.61, 0.7, 0.8, False, "empirical_p90_sensitivity", 1, 1), b) is None
    assert C.certified_order(C.APInterval(0.61, 0.7, 0.8, True, "x", 1, 1), b, same_protocol=False) is None
    assert C.pair_gap(a, b) == [0.4 - 0.6, 0.5 - 0.5]


def test_off_anchor_queries_interpolate_and_count_unsupported():
    lab = np.zeros(4, dtype=[("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"), ("class_confidence", "<f4"), ("track_id", "<u4")])
    lab["t"] = [600_000, 700_000, 600_000, 800_000]
    lab["x"] = [10, 30, 100, 100]
    lab["y"] = 20
    lab["w"] = 40
    lab["h"] = 40
    lab["track_id"] = [1, 1, 2, 2]
    qs, uns, out = B.queries(lab, B.FILTERS["gen1"], phase_us=50_000)
    assert uns >= 1
    q, _, _ = B.queries(lab[:2], B.FILTERS["gen1"], phase_us=50_000)
    assert len(q) == 1 and q[0]["q"] == 650_000 and q[0]["gt"][0][0] == pytest.approx(20.0)
    assert np.isinf(q[0]["env"]["cx_hi"][0])
    env = {"kind": "hard_kinematic_certificate", "accel_px_s2": 400.0, "log_size_rate_per_s": 1.0}
    q, _, out = B.queries(lab[:2], B.FILTERS["gen1"], phase_us=50_000, envelope=env)
    assert q[0]["env"]["cx_hi"][0] - q[0]["env"]["cx_lo"][0] == pytest.approx(2 * 400 * 0.05 * 0.05 / 2)
    assert out == 0


def _cli(*args, env=None):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="", **(env or {}))
    return subprocess.run([sys.executable, "-m", "openevent", "bench", *args], capture_output=True, text=True, timeout=3600, env=e)


def test_bench_help_and_usage_errors():
    r = _cli("--help")
    assert r.returncode == 0 and "--clock" in r.stdout and "--motion-envelope" in r.stdout
    r = _cli("--model", "rvt-s", "--dataset", "gen1", "--split", "test", "--clock", "jetson25w")
    assert r.returncode == 2 and "sealed" in r.stderr
    r = _cli("--model", "rvt-s", "--dataset", "gen1", "--split", "val30", "--clock", "blackwell", "--batch", "2", "--cameras", "2")
    assert r.returncode == 2 and "q=1" in r.stderr
    r = _cli("--model", "rvt-s-1mpx", "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w")
    assert r.returncode == 2 and "1mpx" in r.stderr
    r = _cli("--model", "rvt-s", "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w", "--batch", "10", "--cameras", "10")
    assert r.returncode == 2


def test_scores_table_is_report_only(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"schema_version": 1, "kind": "openevent.scores", "run_key": "abc", "clock_sha256": "f" * 64, "schedule": [0],
                             "methods": [{"name": "a", "offline_ap": 0.5, "clock_ap": 0.3}, {"name": "b", "offline_ap": 0.4, "clock_ap": 0.35}]}))
    r = _cli("--scores", str(p), "--json")
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["provenance"]["report_only"] and len(doc["summary"]["reversals"]) == 1
    p.write_text(json.dumps({"schema_version": 1, "kind": "openevent.scores", "methods": []}))
    assert _cli("--scores", str(p)).returncode == 2


@pytest.fixture(scope="module")
def live_run(tmp_path_factory):
    if not (os.path.isdir(BUNDLES) and os.path.isdir(os.path.join(GEN1_RAW, "train"))):
        pytest.skip("set OPENEVENT_TEST_* to run external-dataset tests")
    pytest.importorskip("torch")
    d = tmp_path_factory.mktemp("bench")
    data = d / "data"
    data.mkdir()
    os.symlink(GEN1_RAW, data / "gen1")
    env = {"OPENEVENT_DATA": str(data), "OPENEVENT_BUNDLES": BUNDLES}
    r = _cli("--model", "rvt-s,openevent-anytime,s5vit-s", "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w", "--max-clips", "1",
             "--save-detections", str(d / "det.json"), "--out-json", str(d / "live.json"), "--out-md", str(d / "live.md"), env=env)
    assert r.returncode == 0, r.stderr[-4000:]
    return d, env


@need_real
def test_live_bench_jetson_json_and_markdown(live_run):
    d, _ = live_run
    doc = json.loads((d / "live.json").read_text())
    assert {"schema_version", "run_key", "provenance", "audit", "coverage", "models", "pairs"} <= set(doc)
    assert doc["provenance"]["clock"]["name"] == "jetson25w" and doc["coverage"]["queries"] > 50
    for m in doc["models"]:
        assert 0 <= m["clock_ap"] <= 1 and 0 <= m["offline_ap"] <= 1
        iv = m["clock_interval"]
        assert iv["lo"] == iv["pt"] == iv["hi"] and iv["certifiable"]
        assert m["timing_provenance"] == "unscaled_proxy" and m["latency_p50_ms"] == pytest.approx(11.796, abs=1e-3)
    assert {m["name"] for m in doc["models"]} == {"rvt-s-gen1", "openevent-anytime-rvt-s-gen1", "s5vit-s-gen1"}
    md = (d / "live.md").read_text()
    for col in ("offline AP", "clock AP", "AP loss", "Manski [lo, pt, hi]", "width", "p50 ms", "p99 ms", "on-time %", "timing", "Kendall τ_b", "reversals",
                "certified pairs"):
        assert col in md


@need_real
def test_live_and_cache_replays_agree(live_run):
    d, env = live_run
    r = _cli("--detections", str(d / "det.json"), "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w", "--max-clips", "1",
             "--out-json", str(d / "cache.json"), env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    a, b = json.loads((d / "live.json").read_text()), json.loads((d / "cache.json").read_text())
    assert a["run_key"] == b["run_key"]
    A_ = {m["name"]: m for m in a["models"]}
    for m in b["models"]:
        for k in ("offline_ap", "clock_ap", "clock_interval", "phases", "latency_p50_ms", "latency_p99_ms", "on_time"):
            assert A_[m["name"]][k] == m[k], (m["name"], k)


@need_real
def test_cache_blackwell_replay_and_stale_cache(live_run, tmp_path):
    d, env = live_run
    r = _cli("--detections", str(d / "det.json"), "--dataset", "gen1", "--split", "val30", "--clock", "blackwell", "--max-clips", "1",
             "--phase-shifts", "0,25", "--out-json", str(d / "bw.json"), "--out-md", str(d / "bw.md"), env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    doc = json.loads((d / "bw.json").read_text())
    for m in doc["models"]:
        assert m["timing_provenance"] == "unscaled_proxy" and len(m["phases"]) == 2
        assert m["phases"][0]["status"] == "scored" and m["phases"][0]["clock"]["certifiable"]
        assert m["phases"][1]["status"] == "unsupported" and m["phases"][1]["unsupported_queries"] > 0
        assert m["clock_ap"] == m["phases"][0]["clock"]["pt"]
        assert "rate_clipped_windows" in m
    cache = json.loads((d / "det.json").read_text())
    cache["models"]["rvt-s-gen1"]["weights_sha256"] = "0" * 64
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps(cache))
    r = _cli("--detections", str(stale), "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w", "--max-clips", "1", env=env)
    assert r.returncode == 2 and "stale" in r.stderr
    cache = json.loads((d / "det.json").read_text())
    cache["rows"].append(dict(cache["rows"][0]))
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps(cache))
    r = _cli("--detections", str(dup), "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w", "--max-clips", "1", env=env)
    assert r.returncode == 2 and "duplicate" in r.stderr
