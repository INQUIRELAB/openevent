import json
import os
import shutil
import subprocess
import sys
import textwrap
import types
from fractions import Fraction

import numpy as np
import pytest

import openevent as oe
from event_vision_sdk import _audit as A
from event_vision_sdk import _bench as B
from event_vision_sdk import _coco_ap as C

BUNDLES = os.path.expanduser(os.environ.get("OPENEVENT_TEST_BUNDLES", "~/.cache/openevent/test/bundles"))
GEN1_RAW = os.path.expanduser(os.environ.get("OPENEVENT_TEST_GEN1_RAW", "~/.cache/openevent/test/gen1"))
GEN1 = os.path.join(GEN1_RAW, "train")
REG = os.path.expanduser(os.environ.get("OPENEVENT_TEST_REGISTRY", "~/.cache/openevent/test/registry"))
DVS = os.path.expanduser(os.environ.get("OPENEVENT_TEST_DVSCLEAN", "~/.cache/openevent/test/DVSCLEAN"))
CLIP = "17-04-10_18-36-50_500000_60500000"
TD = os.path.join(GEN1, f"{CLIP}_td.dat.h5")
LABEL_DT = [("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"), ("class_confidence", "<f4"), ("track_id", "<u4")]


def _have(*paths):
    return pytest.mark.skipif(not all(os.path.exists(p) for p in paths), reason="set OPENEVENT_TEST_* to run external-dataset tests")


need_models = pytest.mark.skipif(not (os.path.isdir(BUNDLES) and os.path.isfile(TD)), reason="set OPENEVENT_TEST_* to run external-dataset tests")


def _oe(*args, env=None, timeout=1800):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="", **(env or {}))
    return subprocess.run([sys.executable, "-m", "openevent", *args], capture_output=True, text=True, timeout=timeout, env=e)


def _sealed_labels(tmp_path):
    lab = tmp_path / "gen1" / "test" / "l.npy"
    lab.parent.mkdir(parents=True)
    np.save(lab, np.array([(1,), (17,)], dtype=[("t", "i8")]))
    (tmp_path / "alias.npy").symlink_to(lab)
    (tmp_path / "aliasdir").symlink_to(lab.parent, target_is_directory=True)
    return [lab, tmp_path / "alias.npy", tmp_path / "aliasdir" / "l.npy"]


def test_r1_sealed_labels_refused_in_api_before_any_read(tmp_path, monkeypatch):
    labs = _sealed_labels(tmp_path)
    folder = tmp_path / "open" / "train"
    folder.mkdir(parents=True)
    (folder / f"{CLIP}_td.dat.h5").write_bytes(b"\0" * 64)
    target = tmp_path / "event.raw"
    target.write_bytes(b"\0" * 64)
    reads = []
    monkeypatch.setattr(A.np, "load", lambda *a, **k: reads.append(a) or (_ for _ in ()).throw(AssertionError("np.load ran")))
    for lab in labs:
        with pytest.raises(oe.datasets.SealedSplitError):
            oe.datasets.audit(tmp_path / "open", dataset="gen1", labels=lab)
        with pytest.raises(oe.datasets.SealedSplitError):
            A.audit(str(target), str(lab))
    assert reads == []


@pytest.mark.parametrize("which", [0, 1, 2])
def test_r1_sealed_labels_refused_by_both_cli_modes(tmp_path, which):
    lab = _sealed_labels(tmp_path)[which]
    folder = tmp_path / "open"
    folder.mkdir()
    r = _oe("audit", str(folder), "--dataset", "gen1", "--labels", str(lab), "--json")
    assert r.returncode != 0 and "sealed" in (r.stderr + r.stdout).lower(), r.stdout[-500:]
    target = TD if os.path.isfile(TD) else str(tmp_path / "x.npy")
    if not os.path.isfile(target):
        np.save(target, np.zeros(1))
    r = _oe("audit", target, "--labels", str(lab), "--json")
    assert r.returncode != 0 and "sealed" in (r.stderr + r.stdout).lower(), r.stdout[-500:]


def _clean_window():
    rec = oe.open(TD)
    ev = next(iter(rec.stream(delta_t=50_000, start_ts=0, skip_empty=False, layout="soa")))
    return {"x": ev.x, "y": ev.y, "p": ev.p, "t": ev.t}


@need_models
def test_r2_wrapped_timestamps_rejected_and_state_untouched():
    pytest.importorskip("torch")
    m = oe.models.load("openevent-anytime", bundle_root=BUNDLES)
    clean = oe.models.load("openevent-anytime", bundle_root=BUNDLES)
    m.reset(start_us=0)
    clean.reset(start_us=0)
    bad = {k: np.ones(5, dtype="i8") for k in "xyp"} | {"t": np.array([10, 2 ** 63 - 1, -2 ** 63, -1, 11], dtype="i8")}
    with pytest.raises(ValueError):
        m.step(bad, 50_000)
    late = {k: np.ones(3, dtype="i8") for k in "xyp"} | {"t": np.array([10, 60_000, 70_000], dtype="i8")}
    with pytest.raises(ValueError):
        m.step(late, 50_000)
    w = _clean_window()
    a, b = m.step(w, 50_000), clean.step(w, 50_000)
    assert a.t_end_us == b.t_end_us == 50_000
    for k in ("boxes_xyxy", "scores", "class_ids"):
        assert np.array_equal(getattr(a, k), getattr(b, k)) and getattr(a, k).tobytes() == getattr(b, k).tobytes()


def test_r2_clip_boxes_contract():
    from openevent.models._adapters import clip_boxes
    b = clip_boxes(np.array([[-5, -3, 400, 300], [100, 50, 90, 40], [310, 250, 320, 260]], np.float32), (304, 240))
    assert b.dtype == np.float32 and b.flags.c_contiguous
    assert (b[:, 0::2] >= 0).all() and (b[:, 0::2] <= 304).all() and (b[:, 1::2] >= 0).all() and (b[:, 1::2] <= 240).all()
    assert (b[:, 2] >= b[:, 0]).all() and (b[:, 3] >= b[:, 1]).all()


@need_models
def test_r2_real_boxes_inside_sensor_and_s5_reset_clears_cadence():
    pytest.importorskip("torch")
    r = oe.models.load("rvt-s", bundle_root=BUNDLES)
    r.reset(start_us=0)
    rec = oe.open(TD)
    W, H = r.card.sensor_wh
    outs = [r.step(ev, 50_000) for _, ev in zip(range(6), rec.stream(delta_t=50_000, start_ts=0, skip_empty=False, layout="soa"))]
    for d in outs:
        b = d.boxes_xyxy
        assert (b[:, 0::2] >= 0).all() and (b[:, 0::2] <= W).all() and (b[:, 1::2] >= 0).all() and (b[:, 1::2] <= H).all()
    s = oe.models.load("openevent-anytime-s5-s", bundle_root=BUNDLES)
    s.reset(start_us=0)
    s.step({k: np.array([], dtype="i8") for k in "xypt"}, 150_000)
    rep = s.spectral_report()
    assert rep.last_dt_us == 150_000 and rep.rho_discrete_step is not None
    s.reset(start_us=0)
    rep = s.spectral_report()
    assert rep.rho_discrete_step is None and rep.last_dt_us is None


def test_r3_strict_split_load_sees_sibling_leak(tmp_path):
    root = tmp_path / "sibling"
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir()
    (root / "train" / "17-04-10_18-36-50_cut_1_td.npy").write_bytes(b"a")
    (root / "val" / "17-04-10_18-36-50_500000_60500000_td.npy").write_bytes(b"bb")
    assert _oe("audit", str(root), "--dataset", "gen1", "--strict").returncode == 1
    with pytest.raises(ValueError, match="audit"):
        oe.datasets.load("gen1", "val", root=root, strict=True)
    v = oe.datasets.load("gen1", "val", root=root, strict=False)
    assert not v.audit_report.ok and v.audit_report.leakage["capture_overlap"]


def test_r3_flat_root_without_membership_raises(tmp_path):
    flat = tmp_path / "dsec"
    flat.mkdir()
    (flat / "nowhere_00_a_events_left.zip").write_bytes(b"PK\x05\x06" + b"\0" * 18)
    for split in ("train", "test"):
        with pytest.raises(ValueError):
            oe.datasets.load("dsec", split, root=flat, audit=False)


@pytest.mark.parametrize("ds", ["dsec", "dsec-det", "m3ed"])
def test_r3_flat_registry_never_relabels_one_file_as_two_splits(ds):
    p = os.path.join(REG, ds)
    if not os.path.isdir(p):
        pytest.skip("set OPENEVENT_TEST_* to run external-dataset tests")
    got = {}
    for split in ("train", "test"):
        try:
            v = oe.datasets.load(ds, split, root=p, audit=False)
        except ValueError:
            got[split] = set()
            continue
        got[split] = {os.path.realpath(os.fspath(c.event_ref if not isinstance(c.event_ref, tuple) else c.event_ref[0])) for c in v.clips}
        for c in v.clips:
            assert c.split in (split, "all", None) or c.split == split
    assert not (got["train"] & got["test"]), got
    if ds == "dsec":
        assert any("thun_00_a" in f for f in got["train"]) and all("thun_00_a" not in f for f in got["test"])


def test_r4_run_key_binds_scored_bytes(tmp_path):
    ev, lab = tmp_path / "a_td.dat.h5", tmp_path / "a_bbox.npy"
    ev.write_bytes(b"e" * 32)
    lab.write_bytes(b"l" * 32)
    view = types.SimpleNamespace(manifest=None, clips=[types.SimpleNamespace(clip_id="a", event_ref=str(ev), label_ref=str(lab))])
    d0 = B._verify_scored(view, [0])
    lab.write_bytes(b"l" * 31 + b"m")
    d1 = B._verify_scored(view, [0])
    assert d0["digest"] != d1["digest"] and d0["files"] == 2
    pin = types.SimpleNamespace(entries=[types.SimpleNamespace(logical_path="x/a_bbox.npy", sha256=B._file_sha(str(lab))[::-1])], clips={"a": 1})
    with pytest.raises(B.BenchError, match="pinned"):
        B._verify_scored(types.SimpleNamespace(manifest=pin, clips=view.clips), [0])


@pytest.fixture(scope="module")
def cache_run(tmp_path_factory):
    if not (os.path.isdir(BUNDLES) and os.path.isdir(GEN1)):
        pytest.skip("set OPENEVENT_TEST_* to run external-dataset tests")
    pytest.importorskip("torch")
    d = tmp_path_factory.mktemp("fixr1")
    data = d / "data"
    data.mkdir()
    os.symlink(GEN1_RAW, data / "gen1")
    env = {"OPENEVENT_DATA": str(data), "OPENEVENT_BUNDLES": BUNDLES}
    r = _oe("bench", "--model", "rvt-s,openevent-anytime", "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w", "--max-clips", "1",
            "--save-detections", str(d / "det.json"), "--out-json", str(d / "live.json"), env=env)
    assert r.returncode == 0, r.stderr[-4000:]
    return d, env


@need_models
def test_r4_corrupt_label_gates_bench_with_cache(cache_run, tmp_path):
    d, env = cache_run
    v = oe.datasets.load("gen1", "val30", root=GEN1_RAW, audit=False)
    c = v.clips[0]
    p = tmp_path / "corrupt" / "gen1" / "val30"
    p.mkdir(parents=True)
    for f in (c.event_ref, c.label_ref):
        shutil.copyfile(f, p / os.path.basename(f))
    f = p / os.path.basename(c.label_ref)
    b = f.read_bytes()
    f.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
    assert _oe("audit", str(p), "--dataset", "gen1", "--split", "val30", "--strict").returncode == 1
    r = _oe("bench", "--model", "rvt-s,openevent-anytime", "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w", "--max-clips", "1",
            "--detections", str(d / "det.json"), "--json", env=dict(env, OPENEVENT_DATA=str(tmp_path / "corrupt")))
    assert r.returncode == 2 and "nothing was scored" in r.stderr, (r.returncode, r.stderr[-1500:])
    assert not r.stdout.strip()


@need_models
def test_r4_complete_split_and_data_digest(cache_run):
    d, _ = cache_run
    doc = json.loads((d / "live.json").read_text())
    assert doc["coverage"]["expected_clips"] == 30 and doc["coverage"]["complete_split"] is False
    assert doc["provenance"]["data_files"] == 2 and doc["provenance"]["data_pinned_files"] == 2
    v = oe.datasets.load("gen1", "val30", root=GEN1_RAW, audit=False)
    sel = sorted(range(len(v)), key=lambda i: v.clips[i].clip_id)[:1]
    assert B._verify_scored(v, sel)["digest"] == doc["provenance"]["data_sha256"]


@need_models
def test_r6_unsupported_queries_withhold_whole_split_certificate(cache_run, tmp_path):
    d, env = cache_run
    envf = tmp_path / "envelope.json"
    envf.write_text(json.dumps({"kind": "empirical_p90_sensitivity", "accel_px_s2": 5000, "log_size_rate_per_s": 10}))
    r = _oe("bench", "--model", "rvt-s,openevent-anytime", "--dataset", "gen1", "--split", "val30", "--clock", "jetson25w", "--max-clips", "1",
            "--detections", str(d / "det.json"), "--cadence-ms", "25", "--motion-envelope", str(envf), "--json", env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    doc = json.loads(r.stdout)
    s = doc["summary"]
    assert doc["coverage"]["unsupported_queries"] > 0
    assert s["certified_pairs"] == 0 and s["certificate_withheld"] and s["unsupported_queries"] == doc["coverage"]["unsupported_queries"]
    for p in doc["pairs"]:
        assert p["certified"] is False and p["conditional_on_scored_subset"] is True


def _iv(x):
    return C.APInterval(x, x, x, True, "exact", 1, 1)


def test_r6_display_ties_never_certify_but_json_keeps_gap():
    a = float(np.nextafter(0.5, 1.0))
    assert B._pct(a) == B._pct(0.5)
    assert C.certified_order(_iv(a), _iv(0.5)) == 1
    assert C.certified_order(_iv(a), _iv(0.5), digits=2) == 0
    assert C.certified_order(_iv(0.51), _iv(0.5), digits=2) == 1
    m = [{"name": "a", "offline_ap": 0.6, "clock_ap": a, "ranked": True, "_iv": _iv(a), "gt_digest": "g"},
         {"name": "b", "offline_ap": 0.5, "clock_ap": 0.5, "ranked": True, "_iv": _iv(0.5), "gt_digest": "g"}]
    s, pairs = B.summarize([dict(x) for x in m])
    assert s["certified_pairs"] == 1 and s["display_certified_pairs"] == 0 and pairs[0]["gap"][0] > 0
    s, pairs = B.summarize([dict(x) for x in m], unsupported=3)
    assert s["certified_pairs"] == 0 and s["subset_certified_pairs"] == 1 and s["certificate_withheld"]
    assert pairs[0]["certified"] is False and pairs[0]["subset_certified"] and pairs[0]["conditional_on_scored_subset"]
    doc = {"provenance": {"dataset": "gen1", "split": "val30", "clock": {"name": "x"}, "quantile": "p50", "cameras": 1, "batch": 1, "filter": "f"},
           "models": [], "summary": s, "coverage": {"clips": 1, "queries": 1, "unsupported_queries": 3, "phases_us": [0]}}
    md = B.markdown(doc)
    assert "certified pairs: 0 of 1" in md and "withheld" in md


_R7 = textwrap.dedent("""
    import sys, threading
    import torch
    import openevent as o
    from hydra import initialize
    from hydra.core.global_hydra import GlobalHydra
    B = sys.argv[1]
    with initialize(version_base=None, config_path=None, job_name="caller"):
        before = GlobalHydra.instance().hydra
        p = list(sys.path)
        o.models.load("openevent-anytime", bundle_root=B)
        o.models.load("s5vit-s", bundle_root=B)
        assert GlobalHydra.instance().is_initialized() and GlobalHydra.instance().hydra is before, "caller hydra lost"
        assert sys.path == p, [x for x in sys.path if x not in p]
    original = torch.load
    stop = threading.Event()
    seen = []
    def watcher():
        while not stop.wait(0.0005):
            if torch.load is not original:
                seen.append(getattr(torch.load, "__name__", "?"))
                break
    t = threading.Thread(target=watcher)
    t.start()
    try:
        m = o.models.load("evrtdetr", bundle_root=B)
    finally:
        stop.set()
        t.join()
    assert not seen and torch.load is original, seen
    print("ok", type(m).__name__)
""")


@need_models
def test_r7_hydra_torch_load_and_sys_path_untouched(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("hydra")
    s = tmp_path / "r7.py"
    s.write_text(_R7)
    r = subprocess.run([sys.executable, str(s), BUNDLES], capture_output=True, text=True, timeout=900, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-3000:]


def test_r7_declared_extras_and_no_not_implemented():
    import importlib.metadata as md
    import inspect
    req = md.requires("event-vision-sdk") or []
    extras = {}
    for x in req:
        if "extra ==" in x:
            name = x.split("extra ==")[1].strip().strip("'\"")
            extras.setdefault(name, []).append(x.split(";")[0].strip())
    if not extras:
        pytest.skip("installed metadata carries no extras")
    assert any(r.startswith("scipy") for r in extras.get("s5", []))
    assert {r.split(">")[0] for r in extras.get("evrt", [])} >= {"psutil", "scipy"}
    assert {r.split(">")[0] for r in extras.get("zoo", [])} >= {"torch", "torchvision", "hydra-core", "einops", "scipy", "psutil", "h5py", "hdf5plugin"}
    assert "NotImplementedError" not in inspect.getsource(B)
    assert getattr(B.ClockProfile.service, "__isabstractmethod__", False)
    assert "ModelCard" in (oe.models.load.__doc__ or "")
    r = _oe("--help")
    assert "EVENT_VISION_SDK_HDF5_LIBRARY" in r.stdout and "h5py" in r.stdout


def _exact_iou(d, g):
    d = [Fraction(float(v)) for v in d]
    g = [Fraction(float(v)) for v in g]
    iw = max(Fraction(0), min(d[0] + d[2], g[0] + g[2]) - max(d[0], g[0]))
    ih = max(Fraction(0), min(d[1] + d[3], g[1] + g[3]) - max(d[1], g[1]))
    inter = iw * ih
    union = d[2] * d[3] + g[2] * g[3] - inter
    return inter / union if union > 0 else Fraction(0)


def _env1(g):
    cx, cy, w, h = g[0] + g[2] / 2, g[1] + g[3] / 2, g[2], g[3]
    return {f"{q}_{b}": np.array([v]) for q, v in zip(("cx", "cy", "w", "h"), (cx, cy, w, h)) for b in ("lo", "hi")}


def test_interval_iou_boundary_witness_contains_exact_and_summarize_runs():
    g = [[100.0, 0.0, 50.0, 30.0]]
    d = [[95.94594594594595, 0.0, 50.0, 30.0]]
    e = _env1(g[0])
    lo, hi = C.interval_iou(np.array(d), e)
    ex = _exact_iou(d[0], g[0])
    pt = C.iou_xywh(d, g)[0, 0]
    assert pt == 0.8499999999999996 and ex > Fraction(85, 100) > Fraction(float(pt))
    assert 0 <= Fraction(float(lo[0, 0])) <= Fraction(float(pt)) and ex <= Fraction(float(hi[0, 0])) <= 1
    assert lo[0, 0] < 0.85 <= hi[0, 0]
    out = C.summarize([dict(id=0, gt=g, dt=d, gt_cls=[1], dt_cls=[1], scores=[0.9], gt_env=e)], [1])
    assert out.lo <= out.pt <= out.hi


@pytest.mark.parametrize("thr", [float(x) for x in C.IOU_THRS])
def test_r8_every_coco_threshold_both_sides(thr):
    g = np.array([100.0, 0.0, 50.0, 30.0])
    for step in (-3, -2, -1, 0, 1, 2, 3):
        dx = Fraction(50) * (1 - Fraction(thr)) / (1 + Fraction(thr))
        x = float(np.nextafter(float(Fraction(100) - dx), -np.inf if step < 0 else np.inf)) if step else float(Fraction(100) - dx)
        for _ in range(abs(step) - 1):
            x = float(np.nextafter(x, -np.inf if step < 0 else np.inf))
        d = np.array([[x, 0.0, 50.0, 30.0]])
        lo, hi = C.interval_iou(d, _env1(g))
        ex = _exact_iou(d[0], g)
        assert 0 <= Fraction(float(lo[0, 0])) <= ex <= Fraction(float(hi[0, 0])) <= 1, (thr, step, x)


def test_r8_random_and_adversarial_boxes_bracket_exact_iou():
    rng = np.random.default_rng(20261124)
    n = 10_000
    bad = 0
    for i in range(n):
        g = np.r_[rng.uniform(0, 300, 2), rng.uniform(1, 120, 2)]
        if i % 2:
            thr = float(rng.choice(C.IOU_THRS))
            dx = Fraction(float(g[2])) * (1 - Fraction(thr)) / (1 + Fraction(thr))
            x = float(Fraction(float(g[0])) - dx)
            for _ in range(int(rng.integers(0, 3))):
                x = float(np.nextafter(x, rng.choice([-np.inf, np.inf])))
            d = np.array([[x, g[1], g[2], g[3]]])
            env = _env1(g)
        else:
            d = np.array([np.r_[g[:2] + rng.normal(0, 8, 2), np.maximum(g[2:] * rng.uniform(0.6, 1.4, 2), 0.5)]])
            env = _env1(g)
            r = rng.uniform(0, 3, 4)
            for k, rr in zip(("cx", "cy", "w", "h"), r):
                env[f"{k}_lo"] = env[f"{k}_lo"] - rr
                env[f"{k}_hi"] = env[f"{k}_hi"] + rr
            env["w_lo"] = np.maximum(env["w_lo"], 0.0)
            env["h_lo"] = np.maximum(env["h_lo"], 0.0)
        lo, hi = C.interval_iou(d, env)
        flo, fhi = Fraction(float(lo[0, 0])), Fraction(float(hi[0, 0]))
        if i % 2:
            ex = _exact_iou(d[0], g)
            ok = 0 <= flo <= ex <= fhi <= 1
        else:
            corners = []
            for cx in (env["cx_lo"][0], env["cx_hi"][0]):
                for cy in (env["cy_lo"][0], env["cy_hi"][0]):
                    for w in (env["w_lo"][0], env["w_hi"][0]):
                        for h in (env["h_lo"][0], env["h_hi"][0]):
                            corners.append(_exact_iou(d[0], [cx - w / 2, cy - h / 2, w, h]))
            ok = 0 <= flo <= min(corners) and max(corners) <= fhi <= 1
        bad += not ok
    assert bad == 0


@need_models
def test_r8_static_track_motion_envelope_cli(tmp_path):
    pytest.importorskip("torch")
    val = tmp_path / "data" / "gen1" / "val"
    val.mkdir(parents=True)
    shutil.copyfile(TD, val / os.path.basename(TD))
    t = np.arange(1_000_000, 2_250_001, 250_000, dtype=np.uint64)
    lab = np.zeros(len(t), dtype=LABEL_DT)
    lab["t"], lab["x"], lab["y"], lab["w"], lab["h"], lab["class_id"], lab["class_confidence"], lab["track_id"] = t, 100, 60, 60, 40, 0, 1, 7
    np.save(val / f"{CLIP}_bbox.npy", lab)
    for kind, acc in (("hard_kinematic_certificate", 0), ("empirical_p90_sensitivity", 5000)):
        envf = tmp_path / f"{kind}.json"
        envf.write_text(json.dumps({"kind": kind, "accel_px_s2": acc, "log_size_rate_per_s": 0 if acc == 0 else 10}))
        r = _oe("bench", "--model", "rvt-s", "--dataset", "gen1", "--split", "val", "--clock", "jetson25w", "--max-clips", "1",
                "--cadence-ms", "100", "--motion-envelope", str(envf), "--json", env={"OPENEVENT_DATA": str(tmp_path / "data"), "OPENEVENT_BUNDLES": BUNDLES})
        assert r.returncode == 0, r.stderr[-3000:]
        m = json.loads(r.stdout)["models"][0]
        iv = m["clock_interval"]
        assert iv["lo"] <= iv["pt"] <= iv["hi"]


@_have(DVS)
def test_r5_dvsclean_real_and_simulated_read_through_view():
    for split in ("real", "simulated"):
        v = oe.datasets.load("dvsclean", split, root=DVS, audit=False)
        rec = v.open(0)
        ev = rec.read()
        assert len(ev) > 0
        chunk = next(iter(rec.stream(delta_t=10_000)))
        assert len(chunk) > 0
        lab = v.labels(0)
        if split == "real":
            assert lab is None
        else:
            assert lab is not None and len(lab) == len(ev)


@_have(os.path.join(DVS, "real_data"))
def test_r5_unlabeled_real_dvsclean_is_unsupported_not_error():
    r = oe.datasets.audit(os.path.join(DVS, "real_data"), dataset="dvsclean")
    sc = r.probes["shortcuts"]
    assert sc["status"] == "unsupported" and not sc["unreadable"]
    assert not [i for i in r.issues if i["severity"] == "error" and "label" in i["message"]]
    assert r.probes["reader"]["files"] > 0 and r.coverage["reader"]["planned"] > 0


@_have(os.path.join(REG, "dsec"), os.path.join(REG, "dsec-det"), os.path.join(REG, "m3ed"), os.path.join(REG, "fred"))
def test_r5_per_dataset_open_and_labels():
    v = oe.datasets.load("dsec", "train", root=os.path.join(REG, "dsec"), audit=False)
    assert len(next(iter(v.open(0).stream(delta_t=10_000)))) > 0
    assert np.asarray(v.labels(0)).dtype.kind == "i"
    v = oe.datasets.load("dsec-det", "train", root=os.path.join(REG, "dsec-det"), audit=False)
    assert len(next(iter(v.open(0).stream(delta_t=10_000)))) > 0
    assert "t" in v.labels(0).dtype.names
    v = oe.datasets.load("m3ed", "all", root=os.path.join(REG, "m3ed"), audit=False)
    lab = v.labels(0)
    assert lab["Cn_T_C0"].shape[1:] == (4, 4) and len(lab["ts"]) == len(lab["Cn_T_C0"])
    assert len(next(iter(v.open(0).stream(delta_t=10_000)))) > 0
    v = oe.datasets.load("fred", "test", root=os.path.join(REG, "fred"), audit=False)
    assert len(next(iter(v.open(0).stream(delta_t=10_000)))) > 0
    assert len(v.labels(0)["t"]) > 0


@_have(os.path.join(REG, "m3ed"), os.path.join(REG, "fred"))
def test_r5_reader_probe_plans_m3ed_and_fred():
    for ds in ("m3ed", "fred"):
        r = oe.datasets.audit(os.path.join(REG, ds), dataset=ds)
        assert r.coverage["reader"]["planned"] > 0, (ds, r.coverage["reader"])


@_have(BUNDLES)
def test_r7_hydra_retained_handle_and_concurrent_observer(monkeypatch):
    import threading
    import time
    import hydra
    from hydra.core.global_hydra import GlobalHydra
    monkeypatch.setenv("OPENEVENT_BUNDLES", BUNDLES)
    with hydra.initialize(version_base=None):
        g = GlobalHydra.instance()
        h = g.hydra
        assert h is not None
        before_loader = g.config_loader()
        foreign = []
        stop = False

        def obs():
            while not stop:
                cur = GlobalHydra.instance().hydra
                if cur is not h:
                    foreign.append(cur)
                time.sleep(0.0005)

        t = threading.Thread(target=obs, daemon=True)
        t.start()
        import importlib.util
        names = ["rvt-s", "s5vit-s", "sast", "leod", "openevent-anytime"]
        if importlib.util.find_spec("timm") is not None:
            names.append("sate")
        try:
            for name in names:
                oe.models.load(name, device="cpu")
        finally:
            stop = True
            t.join(timeout=2.0)
        assert g.hydra is h
        assert GlobalHydra.instance().hydra is h
        assert g.config_loader() is before_loader
        assert not foreign


@_have(GEN1, BUNDLES)
def test_r7_deterministic_fast_audit_reproducible(monkeypatch):
    monkeypatch.setenv("OPENEVENT_BUNDLES", BUNDLES)
    r1 = oe.datasets.audit(GEN1, dataset="gen1", split="val30")
    r2 = oe.datasets.audit(GEN1, dataset="gen1", split="val30")
    assert r1.coverage["mode"]["sampling"] == "deterministic-count"
    assert r1.issues == r2.issues
    assert r1.integrity == r2.integrity
    assert r1.probes["reader"] == r2.probes["reader"]
