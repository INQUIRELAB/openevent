import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

BUNDLES = os.path.expanduser(os.environ.get("OPENEVENT_TEST_BUNDLES", "~/.cache/openevent/test/bundles"))
GEN1 = os.path.expanduser(os.environ.get("OPENEVENT_TEST_GEN1", "~/.cache/openevent/test/gen1/train"))
CLIP = "17-04-10_18-36-50_500000_60500000"
ARCHS = ["rvt-s", "rvt-b", "s5vit-s", "s5vit-b", "leod", "sast", "evrtdetr", "openevent-anytime-rvt-s", "openevent-anytime-s5-s"]
SENTINELS = ("models", "utils", "config", "data")

need_real = pytest.mark.skipif(not (os.path.isdir(BUNDLES) and os.path.isfile(os.path.join(GEN1, f"{CLIP}_td.dat.h5"))),
                               reason="set OPENEVENT_TEST_* to run external-dataset tests")


def _torch():
    return pytest.importorskip("torch")


def test_card_only_load_needs_no_torch_or_network():
    code = textwrap.dedent("""
        import sys, socket
        sys.modules['torch'] = None
        socket.socket = None
        import openevent as oe
        card = oe.models.load('RVT-S', pretrained=False)
        assert type(card).__name__ == 'ModelCard' and card.name == 'rvt-s-gen1'
        assert oe.models.info('openevent-anytime').weights_sha256 == '5f75699cc143688992e1a1a9bf82b32b6f35cacc484f449f9b31c1a2df0f1bb8'
        assert oe.models.info('openevent-anytime-s5-s').weights_sha256 == '19b2f38bb178be3d24dd70fa78aadc02693f1ee12bf3eb1d7ed676354eae3e46'
        names = oe.models.list()
        assert len(names) >= 20 and 'evrtdetr-r18-gen1' in names
        assert 'evrtdetr-r18-gen1' not in oe.models.list(available_only=True)
        assert set(oe.models.list(family='openevent-anytime')) == {'openevent-anytime-rvt-s-gen1', 'openevent-anytime-s5-s-gen1'}
        assert all(oe.models.info(n).dataset == '1mpx' for n in oe.models.list(dataset='1mpx'))
        for bad, err in (('rvt', ValueError), ('no-such-net', KeyError)):
            try:
                oe.models.info(bad)
            except err:
                pass
            else:
                raise SystemExit(f'{bad} did not raise {err.__name__}')
        assert 'torch' not in [k for k, v in sys.modules.items() if v is not None and k.split('.')[0] == 'torch']
        print('ok')
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr


def test_bundle_precedence(monkeypatch, tmp_path):
    import openevent.models as M
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for d in (a, b, c):
        d.mkdir()
    monkeypatch.setenv("OPENEVENT_BUNDLES", str(b))
    monkeypatch.setenv("EVENT_VISION_SDK_BUNDLES", str(c))
    roots = [os.path.abspath(r) for r in M.bundle_roots(str(a))]
    assert roots[:3] == [str(a), str(b), str(c)]
    assert any(r.endswith(os.path.join(".cache", "openevent", "bundles")) for r in roots)
    assert roots.index(next(r for r in roots if r.endswith(os.path.join("openevent", "bundles")))) < \
        roots.index(next(r for r in roots if r.endswith(os.path.join("event-vision-sdk", "bundles"))))


def test_unavailable_and_offline_cards_fail_cleanly():
    import openevent as oe
    with pytest.raises(FileNotFoundError):
        oe.models.load("evrtdetr-r18-gen1", bundle_root=BUNDLES)
    with pytest.raises(ValueError):
        oe.models.load("rvt-s", streaming="sometimes", pretrained=False)
    with pytest.raises(ValueError):
        oe.models.load("rvt-s", spectral_margin=1.5, pretrained=False)


def test_bad_digest_fails_before_torch_load(tmp_path, monkeypatch):
    torch = _torch()
    import openevent as oe
    if not os.path.isdir(os.path.join(BUNDLES, "rvt_code")):
        pytest.skip("rvt code bundle absent")
    (tmp_path / "rvt-s-gen1").mkdir()
    (tmp_path / "rvt-s-gen1" / "weights.pt").write_bytes(b"not the pinned checkpoint")
    os.symlink(os.path.join(BUNDLES, "rvt_code"), tmp_path / "rvt_code")
    called = []
    monkeypatch.setattr(torch, "load", lambda *a, **k: called.append(a) or (_ for _ in ()).throw(AssertionError("torch.load ran")))
    with pytest.raises(ValueError, match="(?i)sha-?256"):
        oe.models.load("rvt-s", bundle_root=str(tmp_path))
    assert called == []


def _windows(card, n=4, seed=0):
    import openevent as oe
    dt = card.nominal_dt_us
    if card.dataset == "gen1":
        return list(oe.open(os.path.join(GEN1, f"{CLIP}_td.dat.h5")).stream(delta_t=dt, start_ts=0, skip_empty=False, layout="soa"))[10:10 + n], 10 * dt
    rng = np.random.default_rng(seed)
    w, h = card.sensor_wh
    out = []
    for k in range(n):
        m = 150_000
        out.append({"x": rng.integers(0, w, m).astype(np.uint16), "y": rng.integers(0, h, m).astype(np.uint16),
                    "p": rng.integers(0, 2, m).astype(np.uint8), "t": np.sort(rng.integers((10 + k) * dt, (11 + k) * dt, m))})
    return out, 10 * dt


def _run(model, wins, start):
    model.reset(start_us=start)
    return [model.step(ev, model.card.nominal_dt_us) for ev in wins]


def _same(a, b):
    return all(np.array_equal(x.boxes_xyxy, y.boxes_xyxy) and np.array_equal(x.scores, y.scores) and np.array_equal(x.class_ids, y.class_ids)
               for x, y in zip(a, b))


@need_real
@pytest.mark.parametrize("name", ARCHS)
def test_real_model_steps_causally(name):
    _torch()
    import openevent as oe
    m = oe.models.load(name, bundle_root=BUNDLES, device="cpu")
    wins, start = _windows(m.card)
    first = _run(m, wins, start)
    for d in first:
        assert d.boxes_xyxy.dtype == np.float32 and d.boxes_xyxy.flags.c_contiguous and d.boxes_xyxy.shape[1:] == (4,)
        assert d.scores.dtype == np.float32 and d.class_ids.dtype == np.int32
        assert len(d.boxes_xyxy) == len(d.scores) == len(d.class_ids)
        assert d.class_names == m.card.classes and d.dt_us == m.card.nominal_dt_us
    assert sum(len(d) for d in first) > 0
    assert [d.t_end_us for d in first] == [start + (k + 1) * m.card.nominal_dt_us for k in range(len(wins))]
    again = _run(m, wins, start)
    assert _same(first, again)
    dt = m.card.nominal_dt_us
    m.reset(start_us=start)
    m.step(wins[0], dt)
    bad = {k: np.asarray(v) for k, v in (wins[1].items() if isinstance(wins[1], dict) else
                                           (("x", wins[1].x), ("y", wins[1].y), ("p", wins[1].p), ("t", wins[1].t)))}
    fut = {k: v.copy() for k, v in bad.items()}
    fut["t"] = fut["t"].astype(np.int64)
    fut["t"][-1] = start + 2 * dt
    with pytest.raises(ValueError, match="causal window"):
        m.step(fut, dt)
    assert m.t_end_us == start + dt
    rest = [m.step(ev, dt) for ev in wins[1:]]
    assert _same(first[1:], rest)
    empty = {"x": np.zeros(0, np.uint16), "y": np.zeros(0, np.uint16), "p": np.zeros(0, np.uint8), "t": np.zeros(0, np.int64)}
    e = m.step(empty, dt)
    assert e.t_end_us == start + (len(wins) + 1) * dt
    with pytest.raises(ValueError):
        m.step(empty, dt, t_end_us=e.t_end_us + 2 * dt)
    with pytest.raises(ValueError):
        m.step({**empty, "t": np.zeros(0, np.float64)}, dt)
    if m.card.clock == "fixed":
        with pytest.raises(ValueError):
            m.step(empty, dt // 2)
    else:
        m.step(empty, 20_000)
        m.step(empty, 300_000)
        assert m.metadata()["out_of_training_range"]


@need_real
def test_anytime_accepts_any_dt_and_capped_window():
    _torch()
    import openevent as oe
    m = oe.models.load("openevent-anytime", bundle_root=BUNDLES)
    rec = oe.open(os.path.join(GEN1, f"{CLIP}_td.dat.h5"))
    for dt in (25_000, 100_000):
        m.reset(start_us=0)
        outs = [m.step(ev, dt) for ev, _ in zip(rec.stream(delta_t=dt, start_ts=0, skip_empty=False, layout="soa"), range(8))]
        assert outs[-1].t_end_us == 8 * dt and outs[-1].window_us == dt
    m.reset(start_us=0)
    ev = next(iter(rec.stream(delta_t=50_000, start_ts=0, skip_empty=False, layout="soa")))
    keep = ev.t >= 30_000
    d = m.step({"x": ev.x[keep], "y": ev.y[keep], "p": ev.p[keep], "t": ev.t[keep]}, 50_000, window_us=20_000)
    assert d.window_us == 20_000
    with pytest.raises(ValueError):
        m.step({"x": ev.x[:0], "y": ev.y[:0], "p": ev.p[:0], "t": ev.t[:0]}, 50_000, window_us=60_000)


@need_real
def test_honest_s5_spectral_report_and_margin_gate():
    _torch()
    import openevent as oe
    m = oe.models.load("openevent-anytime-s5-s", bundle_root=BUNDLES)
    r = m.spectral_report()
    assert r.n_modes > 0 and r.n_nonfinite == 0
    assert r.training_rho_max == pytest.approx(0.90)
    assert r.rho_zoh <= 0.90 + 1e-9 and r.rho_zoh > 0.85
    assert 0.9999 < r.rho_discrete_nominal < 1.0
    assert r.discretizer and r.streaming == "published"
    with pytest.raises(ValueError, match="0.9"):
        oe.models.load("openevent-anytime-s5-s", bundle_root=BUNDLES, spectral_margin=0.90)
    ok = oe.models.load("openevent-anytime-s5-s", bundle_root=BUNDLES, spectral_margin=0.99999999)
    assert ok.spectral_report().rho_discrete_nominal <= 0.99999999
    base = oe.models.load("s5vit-s", bundle_root=BUNDLES).spectral_report()
    if base.n_rhp or base.n_nonfinite:
        with pytest.raises(ValueError):
            oe.models.load("s5vit-s", bundle_root=BUNDLES, streaming="continuous")
        oe.models.load("s5vit-s", bundle_root=BUNDLES, streaming="continuous-unchecked")
    else:
        assert oe.models.load("s5vit-s", bundle_root=BUNDLES, streaming="continuous").streaming == "continuous"
    c = oe.models.load("openevent-anytime-s5-s", bundle_root=BUNDLES, streaming="continuous")
    assert c.spectral_report().streaming == "continuous"


_PROBE = textwrap.dedent("""
    import sys, json, types, threading, hashlib
    import numpy as np
    sent = {k: types.ModuleType(k) for k in ("models", "utils", "config", "data")}
    sys.modules.update(sent)
    before = set(sys.modules)
    import torch.distributed.nn.jit.instantiator
    path0 = list(sys.path)
    import openevent as oe
    mode, names = sys.argv[1], sys.argv[2].split(",")
    B, G = sys.argv[3], sys.argv[4]
    rng = np.random.default_rng(0)
    def run(name):
        m = oe.models.load(name, bundle_root=B)
        dt = m.card.nominal_dt_us
        if m.card.dataset == "gen1":
            wins = list(oe.open(G).stream(delta_t=dt, start_ts=0, skip_empty=False, layout="soa"))[10:12]
        else:
            r = np.random.default_rng(1)
            w, h = m.card.sensor_wh
            wins = [{"x": r.integers(0, w, 50000).astype(np.uint16), "y": r.integers(0, h, 50000).astype(np.uint16),
                     "p": r.integers(0, 2, 50000).astype(np.uint8), "t": np.sort(r.integers((10 + k) * dt, (11 + k) * dt, 50000))} for k in range(2)]
        m.reset(start_us=10 * dt)
        outs = [m.step(ev, dt) for ev in wins]
        h = hashlib.sha256()
        for o in outs:
            h.update(o.boxes_xyxy.tobytes()); h.update(o.scores.tobytes()); h.update(o.class_ids.tobytes())
        return h.hexdigest()
    res = {}
    if mode == "threads":
        def guarded(n):
            try:
                res[n] = run(n)
            except BaseException as e:
                res[n] = f"{type(e).__name__}: {e}"
        ts = [threading.Thread(target=guarded, args=(n,)) for n in names]
        [t.start() for t in ts]
        [t.join() for t in ts]
    else:
        for n in names:
            res[n] = run(n)
    assert all(sys.modules[k] is v for k, v in sent.items()), "sentinel clobbered"
    assert sys.path == path0, "sys.path changed"
    for k in ("modules", "evlearn", "psee_adt", "ultralytics"):
        assert k not in sys.modules or k in before, f"generic module {k} registered"
    print(json.dumps(res))
""")


def _probe(mode, names, tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(_PROBE)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, str(script), mode, ",".join(names), BUNDLES, os.path.join(GEN1, f"{CLIP}_td.dat.h5")],
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@need_real
def test_isolation_mixed_process_orders_and_threads_match_cold_runs(tmp_path):
    _torch()
    cold = {}
    for n in ARCHS:
        cold.update(_probe("seq", [n], tmp_path))
    assert _probe("seq", ARCHS, tmp_path) == cold
    assert _probe("seq", ARCHS[::-1], tmp_path) == cold
    assert _probe("threads", ARCHS, tmp_path) == cold


def test_pretrained_false_with_blocked_torch_inside_pytest(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    import openevent as oe
    card = oe.models.load("s5vit-s", pretrained=False)
    assert card.precision == "float32" and card.chunk == 21


def test_stream_windows_feed_model_steps_like_column_dicts():
    import event_vision_sdk as ue
    import openevent as oe
    from openevent.models import _adapters as AD
    ev = np.zeros(5, ue.EVENT_DTYPE)
    ev["x"], ev["y"], ev["p"], ev["t"] = [1, 2, 3, 4, 300], [5, 6, 7, 8, 200], [0, 1, 1, 0, 1], [10, 20, 30, 40, 50]
    want, _ = AD._columns({k: np.asarray(ev[k]) for k in "xypt"}, False)
    got, geo = AD._columns(ev, False)
    assert geo is None and all(np.array_equal(a, b) for a, b in zip(want, got))
    AD.normalize(ev, (304, 240))
    w = next(iter(oe.stream(oe.sample_evt3_path(), window_ms=50)))
    cols = AD._columns(w, False)
    assert len(cols[0][3]) == w.n_events and cols[1] == (w.width, w.height)
    with pytest.raises(ValueError, match="sensor"):
        AD.normalize(w, (w.width + 1, w.height))
