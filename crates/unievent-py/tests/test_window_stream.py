import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("torchmetrics")

import event_vision_sdk as ue
from event_vision_sdk import input as ue_input
from event_vision_sdk._datasets_torch import Detection
from event_vision_sdk.input import Input
from event_vision_sdk.models import _Live, _Streams
from event_vision_sdk.rvt import RVT

W, H, L = 304, 240, 50_000


@pytest.fixture(scope="module")
def stream(tmp_path_factory):
    d = tmp_path_factory.mktemp("window_stream")
    r = np.random.default_rng(11)
    n = 60_000
    t = np.sort(r.integers(130_000, 730_000, n)).astype(np.int64)
    x, y, p = r.integers(0, W, n).astype(np.uint16), r.integers(0, H, n).astype(np.uint16), r.integers(0, 2, n).astype(np.int16)
    path = d / "rec_td.dat"
    ue.write_dat(str(path), ue.Events.from_arrays(x, y, p, t, geometry=(W, H), time_unit="us"))
    back = ue.read(str(path), layout="soa")
    x, y, p, t = (np.asarray(c).astype(np.int64) for c in (back.x, back.y, back.p, back.t))
    times = np.unique(t[[9_000, 20_000, 20_001, 41_000]] + 1)
    labels = np.zeros(len(times), [("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1")])
    labels["t"], labels["x"], labels["y"], labels["w"], labels["h"] = times, 10, 20, 40, 50
    labels["class_id"] = np.arange(len(times)) % 2
    bbox = d / "rec_bbox.npy"
    np.save(bbox, labels)
    return dict(path=str(path), bbox=str(bbox), cols=(x, y, p, t), times=times, geometry=tuple(int(v) for v in back.geometry))


def file_stream(stream, input):
    return Detection(pairs=[(stream["path"], stream["bbox"])], layout="prophesee", split="test", filter=None, input=input)


def replay_stream(stream, input):
    return _Live("replay:" + stream["path"], stream["bbox"], input=input, split="test", filter=None, speed=0.0, geometry=stream["geometry"])


def same(a, b, reset=True):
    a, b = list(a), list(b)
    assert len(a) == len(b) > 0
    for u, v in zip(a, b):
        assert (u.start, u.end) == (v.start, v.end)
        assert u.geometry == v.geometry
        assert (u.tensor is None) == (v.tensor is None)
        if u.tensor is not None:
            assert torch.equal(torch.as_tensor(u.tensor), torch.as_tensor(v.tensor))
        if reset:
            assert u.reset == v.reset
        assert len(u.targets) == len(v.targets)
        for s, q in zip(u.targets, v.targets):
            assert torch.equal(s["boxes"], q["boxes"])
            assert torch.equal(s["labels"], q["labels"])


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
def test_labelled_windows_agree_through_file_sample_and_replay(stream, preset):
    input = Input(preset=preset, bins=10)
    ds, live = file_stream(stream, input), replay_stream(stream, input)
    x, y, p, t = stream["cols"]
    targets = [ds._target(0, k) for k in range(len(ds.ends[0]))]
    every = list(ds.windows())
    same(every, live.windows())
    from_file = [w for w in every if w.targets]
    assert [w.end for w in from_file] == [int(e) for e in stream["times"]]
    assert [w.reset for w in from_file] == [True] + [False] * (len(from_file) - 1)
    same(from_file, input.windows([stream["cols"]], stream["geometry"], ends=stream["times"], targets=targets))
    if preset == "rvt":
        samples = []
        for e, target in zip(ds.ends[0], targets):
            keep = t < int(e)
            samples.append(input.sample((x[keep], y[keep], p[keep], t[keep]), stream["geometry"], target=target))
        same(from_file, samples, reset=False)


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
def test_grid_windows_agree_through_file_and_replay(stream, preset):
    input = Input(preset=preset, bins=10, anchor="grid")
    ds, live = file_stream(stream, input), replay_stream(stream, input)
    grid = list(ds.windows())
    same(grid, live.windows())
    same(grid, _Streams([live]).windows())
    closed = preset == "rvt_2024"
    first = int(stream["cols"][3][0]) // L * L
    assert [w.end for w in grid] == [first + (k + 1) * L - closed for k in range(len(grid))]
    assert [w.reset for w in grid] == [True] + [False] * (len(grid) - 1)
    assert sum(len(w.targets) for w in grid) == len(stream["times"])
    for w in grid:
        assert bool(w.targets) == bool(input.holds(w.end, stream["times"]))


class Recorder:
    predictions = RVT.predictions
    _fits = RVT._fits
    labels, classes, geometry, dataset = None, ("car", "pedestrian"), (W, H), "synthetic"

    def __init__(self, input):
        self.input, self.seen, self.resets = input, [], 0

    def reset(self):
        self.resets += 1

    def step(self, x, detect=True):
        self.seen.append((torch.as_tensor(x).clone(), detect))
        if not detect:
            return [None]
        k = float(len(self.seen))
        return [{"boxes": np.array([[k, k, k + 8, k + 8]], np.float32), "scores": np.array([0.5], np.float32), "labels": np.array([0])}]


def test_rvt_adapter_reads_every_feed_alike(stream):
    input = Input(bins=10, preset="rvt", anchor="grid")
    file_model, live_model, chain_model = Recorder(input), Recorder(input), Recorder(input)
    got = list(file_model.predictions(file_stream(stream, input)))
    other = list(live_model.predictions(replay_stream(stream, input)))
    chain = list(chain_model.predictions(_Streams([replay_stream(stream, input)])))
    for run, model in ((other, live_model), (chain, chain_model)):
        assert len(run) == len(got) == len(stream["times"])
        for (a, s), (b, q) in zip(got, run):
            assert np.array_equal(a["boxes"], b["boxes"])
            assert torch.equal(s["boxes"], q["boxes"])
        assert len(model.seen) == len(file_model.seen)
        assert all(u[1] == v[1] and torch.equal(u[0], v[0]) for u, v in zip(model.seen, file_model.seen))
    grid = list(file_stream(stream, input).windows())
    assert all(torch.equal(g.tensor, s[0]) for g, s in zip(grid, file_model.seen))
    assert [s[1] for s in file_model.seen] == [bool(g.targets) for g in grid]


def test_rvt_adapter_answers_labels_past_the_last_window_with_its_latest_output(stream):
    input = Input(bins=10, preset="rvt", anchor="grid")
    x, y, p, t = stream["cols"]
    keep = t < stream["times"][1]
    ds = file_stream(stream, input)
    targets = [ds._target(0, k) for k in range(len(stream["times"]))]
    grid = list(input.windows([(x[keep], y[keep], p[keep], t[keep])], stream["geometry"], at=stream["times"], targets=targets, in_order=True))
    assert grid[-1].tensor is None and sum(len(w.targets) for w in grid) == len(stream["times"])

    class One:
        def __init__(self):
            self.input = input

        def windows(self, input=None):
            return iter(grids)

    grids = grid
    out = list(Recorder(input).predictions(One()))
    assert len(out) == len(stream["times"])
    assert np.array_equal(out[-1][0]["boxes"], out[-2][0]["boxes"])


def test_rvt_adapter_refuses_labels_past_its_classes(stream):
    input = Input(bins=10, preset="rvt")
    model = Recorder(input)
    model.classes = ("car",)
    with pytest.raises(ValueError, match="pass labels="):
        list(model.predictions(file_stream(stream, input)))


def test_fcos_adapter_reads_every_feed_alike(stream):
    input = Input(bins=10, preset="rvt")
    torch.manual_seed(0)
    model = ue.models.detector(2, input.channels, backbone="resnet18", pretrained=False, score_thresh=0.0)
    model.input = input
    seen = []
    model.register_forward_pre_hook(lambda m, a: seen.extend(i.clone() for i in a[0]))
    ds = file_stream(stream, input)
    a = ue.metrics.detection_map(model, ds, batch_size=2, workers=0, device="cpu")
    from_file = list(seen)
    seen.clear()
    b = ue.models.score_live(model, "replay:" + stream["path"], labels=stream["bbox"], speed=0.0, batch_size=2, device="cpu", log=lambda m: None)
    from_live = list(seen)
    windows = [w.tensor for w in ds.windows() if w.targets]
    assert len(from_file) == len(from_live) == len(windows)
    assert all(torch.equal(u, v) for u, v in zip(from_file, from_live))
    assert all(torch.equal(u, v) for u, v in zip(from_file, windows))
    assert a["map"] == b["map"] and a["map_50"] == b["map_50"]


def test_whole_obeys_window_us():
    r = np.random.default_rng(3)
    n = 5_000
    t = np.sort(r.integers(0, 300_000, n)).astype(np.int64)
    ev = (r.integers(0, 64, n), r.integers(0, 48, n), r.integers(0, 2, n), t)

    @ue_input.representation("_stream_counts")
    def counts(x, y, p, t, start, end, h, w):
        return torch.full((1, h, w), float(len(t)))

    try:
        short = Input("_stream_counts", window_us=10_000).whole(ev, (64, 48))
        full = Input("_stream_counts", window_us=int(t[-1]) - int(t[0]) + 1).whole(ev, (64, 48))
        assert short[0, 0, 0] == int(np.sum(t >= t[-1] + 1 - 10_000))
        assert full[0, 0, 0] == n
        native = Input(window_us=10_000, bins=2, preset="rvt")
        keep = t >= t[-1] + 1 - 10_000
        assert torch.equal(native.whole(ev, (64, 48)), native.whole((ev[0][keep], ev[1][keep], ev[2][keep], t[keep]), (64, 48)))
    finally:
        ue_input._REPRESENTATIONS.pop("_stream_counts")


def test_rvt_code_contract_reads_no_dataset_name():
    from event_vision_sdk.rvt import _checkpoint, _contract
    assert _contract("gen1", None, None) == ((304, 240), ("car", "pedestrian"))
    assert _contract("anything", (640, 480), ("a", "b")) == ((640, 480), ("a", "b"))
    ue_input.register("_stream_ds", labels=None, geometry=(1280, 720), num_classes=3)
    try:
        assert _contract("_stream_ds", None, None) == ((1280, 720), ("0", "1", "2"))
    finally:
        ue_input._DATASETS.pop("_stream_ds")
    with pytest.raises(ValueError, match="pass geometry="):
        _contract("nobody", None, None)
    with pytest.raises(ValueError, match="pass checkpoint="):
        _checkpoint(None, "nobody", "base")


def hot_columns(n=200_000, side=(64, 48), span=400_000):
    r = np.random.default_rng(5)
    t = r.integers(0, span, n).astype(np.int64)
    t[:512] = 123_456
    t[512:900] = L - 1
    t[800:1200] = L
    x, y, p = r.integers(0, side[0], n), r.integers(0, side[1], n), r.integers(0, 2, n)
    x[:1200], y[:1200], p[:1200] = 7, 9, 1
    order = np.argsort(t, kind="stable")
    return x[order].astype(np.int32), y[order].astype(np.int32), p[order].astype(np.int16), t[order]


def gpu_code(input, cols, side=(64, 48)):
    from event_vision_sdk.gpu import RvtStream
    built = RvtStream([], height=side[1], width=side[0], batch=4, device="cpu", input=input)._builder()
    return type(built).__name__, torch.cat([o.clone() for _, o in built.columns(*(torch.from_numpy(c) for c in cols))])


def common_code(input, cols, side=(64, 48)):
    return torch.stack([torch.as_tensor(w.tensor) for w in input.windows([cols], side, origin=0)])


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
@pytest.mark.parametrize("extra", [{}, {"cutoff": 3}, {"cutoff": 7}, {"bins": 5}, {"downsample": 2}])
def test_gpu_code_matches_native_by_name(preset, extra):
    input, cols = Input(preset=preset, **extra), hot_columns()
    kind, got = gpu_code(input, cols)
    assert kind == "_Rvt"
    assert torch.equal(got, common_code(input, cols))


def test_presets_and_cutoffs_differ_on_the_gpu_code():
    cols = hot_columns()
    assert not torch.equal(gpu_code(Input(preset="rvt"), cols)[1], gpu_code(Input(preset="rvt_2024"), cols)[1])
    for preset in ("rvt", "rvt_2024"):
        assert not torch.equal(gpu_code(Input(preset=preset, cutoff=3), cols)[1], gpu_code(Input(preset=preset, cutoff=7), cols)[1])


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
def test_gpu_code_on_unsorted_events_matches_native(preset):
    x, y, p, t = hot_columns()
    t = t.copy()
    t[5_000] = t[4_000] - 3
    input = Input(preset=preset)
    assert torch.equal(gpu_code(input, (x, y, p, t))[1], common_code(input, (x, y, p, t)))


def test_a_setting_the_gpu_code_lacks_takes_effect_or_raises():
    cols = hot_columns(20_000)
    input = Input(lateness_us=0)
    kind, got = gpu_code(input, cols)
    assert kind == "_CommonStream" and torch.equal(got, common_code(input, cols))
    with pytest.raises(TypeError, match="unexpected keyword"):
        gpu_code(Input(nonsense=1), cols)
    with pytest.raises(OverflowError):
        gpu_code(Input(cutoff=300), cols)


def test_input_with_another_setting_raises(stream):
    from event_vision_sdk.gpu import RvtStream
    from event_vision_sdk.models import _settings
    input = Input()
    with pytest.raises(ValueError, match="not both"):
        Detection(pairs=[(stream["path"], stream["bbox"])], layout="prophesee", input=input, window_us=10_000)
    with pytest.raises(ValueError, match="not both"):
        _Live("replay:" + stream["path"], stream["bbox"], input=input, preset="rvt_2024")
    with pytest.raises(ValueError, match="not both"):
        RvtStream([], height=H, width=W, input=input, window_us=10_000)
    with pytest.raises(ValueError, match="not both"):
        _settings(input, None, None, 2)


@pytest.fixture(scope="module")
def labelled_30hz(stream):
    from event_vision_sdk._datasets_torch import _load_prophesee
    times = np.array([200_000 + 33_333 * k for k in range(14) if k not in (5, 6, 7)], np.int64)
    labels = np.zeros(len(times), [("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1")])
    labels["t"], labels["x"], labels["y"], labels["w"], labels["h"] = times, 10, 20, 40, 50
    bbox = stream["bbox"].replace("rec_bbox", "hz30_bbox")
    np.save(bbox, labels)
    ue_input.register("_anchor_ds", labels=_load_prophesee, geometry=stream["geometry"], test=[(stream["path"], bbox)])
    yield stream["path"], bbox, times
    ue_input._DATASETS.pop("_anchor_ds")


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
@pytest.mark.parametrize("anchor", ["label", "grid", "rvt"])
def test_train_score_and_replay_follow_the_anchor(stream, labelled_30hz, preset, anchor):
    from event_vision_sdk._rvt_finetune import _Tracks
    path, bbox, times = labelled_30hz
    input = Input(preset=preset, bins=10, anchor=anchor)
    train = _Tracks("_anchor_ds", None, "test", 0, input)
    score = list(Detection("_anchor_ds", split="test", filter=None, input=input).windows())
    replay = list(_Live("replay:" + path, bbox, input=input, split="test", filter=None, speed=0.0, geometry=stream["geometry"]).windows())
    same(score, replay)
    plan = train.scan(0)
    assert [(w.end, len(w.targets)) for w in score if w.targets] == [(e, len(h)) for e, h in plan if h]
    built, ends = train.windows(0, train.tokens(0)), {w.end: w.tensor for w in score}
    assert all(torch.equal(torch.as_tensor(built[j]), torch.as_tensor(ends[e])) for j, (e, _) in enumerate(plan))
    labelled = {e for e, h in plan if h}
    if anchor == "label":
        assert labelled == {int(t) for t in times}
    elif anchor == "grid":
        assert all((e + (preset == "rvt_2024")) % L == 0 for e in labelled)
    else:
        assert int(times[0]) in labelled and len(labelled) < len(times)


def test_anchor_round_trips_and_a_dataset_item_needs_label(stream):
    assert Input.from_dict(Input(anchor="grid").to_dict()).anchor == "grid"
    old = Input().to_dict()
    old.pop("anchor")
    assert Input.from_dict(old).anchor == "label"
    with pytest.raises(ValueError, match="anchor"):
        Input(anchor="nowhere")
    with pytest.raises(ValueError, match="anchor='label'"):
        next(iter(file_stream(stream, Input(anchor="grid"))))


def native_error(call):
    with pytest.raises(ValueError) as caught:
        call()
    return str(caught.value)


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
@pytest.mark.parametrize("downsample", [1, 2])
@pytest.mark.parametrize("where", ["x", "y", "last", "negative", "all"])
def test_gpu_code_refuses_an_event_outside_the_geometry_as_native_does(preset, downsample, where):
    input = Input(preset=preset, downsample=downsample)
    x, y, p, t = hot_columns()
    x, y = x.copy(), y.copy()
    if where == "x":
        x[28] = 64 + 1
    elif where == "y":
        y[28] = 48
    elif where == "last":
        x[-1] = 64
    elif where == "negative":
        y[3] = -1
    else:
        x += 64
    cols = x, y, p, t
    assert "outside the geometry" in native_error(lambda: common_code(input, cols))
    assert native_error(lambda: gpu_code(input, cols)) == native_error(lambda: common_code(input, cols))


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
@pytest.mark.parametrize("outside", ["some", "last", "all"])
def test_decoded_hdf5_drops_outside_events_as_the_reader_does(tmp_path, preset, outside):
    import h5py
    from event_vision_sdk import _native
    from event_vision_sdk.gpu import RvtStream, _inside
    x, y, p, t = hot_columns()
    x = x.copy()
    if outside == "some":
        x[28::97] = 70
    elif outside == "last":
        x[-500:] = 70
    else:
        x += 64
    path = tmp_path / f"{outside}.h5"
    with h5py.File(path, "w") as f:
        for name, column, kind in (("x", x, "u2"), ("y", y, "u2"), ("p", p, "u1"), ("t", t, "i8")):
            f.create_dataset(f"events/{name}", data=column.astype(kind), chunks=(4096,))
    input = Input(preset=preset)
    rec = _native.open(str(path), geometry=(64, 48))
    native = [torch.as_tensor(w.tensor) for w in input.windows(rec.stream(layout="soa", coalesce=True), (64, 48), origin=0)]
    built = RvtStream([], height=48, width=64, batch=4, device="cpu", input=input)._builder()
    cols = _inside(*(torch.from_numpy(c.astype(np.int64)) for c in (x, y, p, t)), 48, 64)
    got = [o.clone() for _, o in built.columns(*cols)]
    if outside == "all":
        assert native == [] and got == []
    else:
        assert torch.equal(torch.cat(got), torch.stack(native))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the stream decodes HDF5 on the GPU")
def test_gpu_hdf5_stream_with_signed_polarity_and_a_time_regression_matches_the_reader(tmp_path):
    import os
    import subprocess
    import sys
    pytest.importorskip("hdf5plugin")
    pytest.importorskip("numba")
    from event_vision_sdk.gpu import RvtStream
    x, y, p, t = hot_columns()
    t = t.copy()
    t[5_000] = t[4_000] - 3
    path = tmp_path / "signed.h5"
    np.savez(tmp_path / "cols.npz", x=x.astype("u2"), y=y.astype("u2"), p=(2 * p - 1).astype("i1"), t=t)
    write = """
import sys, h5py, hdf5plugin, numpy as np
c = np.load(sys.argv[1])
with h5py.File(sys.argv[2], "w") as f:
    for k in "xypt":
        f.create_dataset(f"events/{k}", data=c[k], chunks=(4096,), **hdf5plugin.Blosc(cname="zstd", clevel=1))
"""
    env = {k: v for k, v in os.environ.items() if k != "HDF5_PLUGIN_PATH"}
    subprocess.run([sys.executable, "-c", write, str(tmp_path / "cols.npz"), str(path)], env=env, check=True, timeout=120)
    input = Input(preset="rvt")
    got = torch.cat([o.cpu() for _, _, o in RvtStream([str(path)], height=48, width=64, batch=4, producers=1, input=input)])
    assert torch.equal(got, common_code(input, (x, y, p, t)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the native RVT path runs on the GPU")
@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
@pytest.mark.parametrize("fmt", ["evt3", "dat"])
@pytest.mark.parametrize("extra", [{}, {"downsample": 2, "cutoff": 3}])
def test_native_gpu_path_matches_the_torch_path_on_raw_and_dat(tmp_path, preset, fmt, extra):
    from event_vision_sdk.gpu import RvtStream
    x, y, p, t = hot_columns()
    ev = ue.Events.from_arrays(x.astype("u2"), y.astype("u2"), p.astype("i2"), t, (64, 48))
    path = str(tmp_path / ("hot.raw" if fmt == "evt3" else "hot_td.dat"))
    if fmt == "evt3":
        ue.write_raw(path, ev, format="evt3")
    else:
        ue.write_dat(path, ev)

    def run(native):
        s = RvtStream([path], height=48, width=64, batch=4, producers=1, input=Input(preset=preset, **extra))
        s.native = native
        return torch.cat([o.cpu() for _, _, o in s]), s

    want, ref = run(False)
    got, fast = run(True)
    assert fast.native_error is None and fast.native_files == 1 and ref.native_files == 0
    assert fast.fallbacks == [] and fast.events == ref.events == len(t)
    assert torch.equal(got, want)


@pytest.mark.parametrize("anchor", ["label", "grid", "rvt"])
def test_the_count_is_the_labelled_windows_scored(stream, labelled_30hz, anchor):
    path, bbox, times = labelled_30hz
    input = Input(bins=10, anchor=anchor)
    ds = Detection("_anchor_ds", split="test", filter=None, input=input)
    live = _Live("replay:" + path, bbox, input=input, split="test", filter=None, speed=0.0, geometry=stream["geometry"])
    labelled = sum(len(w.targets) for w in ds.windows())
    assert len(ds) == len(live) == len(_Streams([live])) == labelled
    assert (labelled < len(times)) == (anchor == "rvt")


def test_rvt_anchor_with_no_label_past_the_first_100_ms_builds_nothing():
    input = Input(preset="rvt_2024", anchor="rvt")
    cols = hot_columns()
    assert input.scored([99_999]) == 0
    assert list(input.labelled([cols], (64, 48), [99_999], [{"boxes": 0}])) == []


def test_released_weights_carry_the_official_recipe(tmp_path, monkeypatch):
    from event_vision_sdk import _datasets_torch, rvt
    from event_vision_sdk.input import read_settings
    official = {"preset": "rvt", "bins": 10}
    monkeypatch.setattr(_datasets_torch, "cache_dir", lambda: str(tmp_path / "cache"))
    monkeypatch.setitem(rvt.CHECKPOINTS, ("gen1", "base"), "https://host/gen1/rvt-b.ckpt")
    path = tmp_path / "rvt" / "gen1_rvt-b.ckpt"
    path.parent.mkdir()
    torch.save({"state_dict": {}}, path)
    rvt._checkpoint(None, "gen1", "base")
    saved, meta = read_settings(path)
    assert (saved.params, saved.anchor, saved.window_us) == (official, "grid", 50_000)
    assert (meta["model"], meta["dataset"], meta["variant"], meta["geometry"]) == ("rvt", "gen1", "base", [304, 240])
    for checkpoint in (None, path, tmp_path / "no_sidecar.ckpt", "https://host/gen1/rvt-b.ckpt"):
        assert rvt._recipe(checkpoint, "gen1").to_dict() == saved.to_dict()
    other = rvt._recipe(None, "my_set")
    assert (other.params["preset"], other.anchor) == ("rvt_2024", "rvt")
    tuned = tmp_path / "tuned.pt"
    Input(preset="rvt", anchor="label").save(tuned, model="rvt")
    assert rvt._recipe(tuned, "gen1").anchor == "label" and rvt._recipe(tuned, "gen1").params["preset"] == "rvt"


def test_finetune_default_settings_follow_the_starting_checkpoint(monkeypatch):
    from event_vision_sdk import _rvt_finetune, models
    seen = {}

    def stop(name, root, split, input, least=0):
        seen["input"] = input
        raise KeyboardInterrupt

    monkeypatch.setattr(_rvt_finetune, "_data", stop)
    monkeypatch.setattr(_rvt_finetune, "_rvt_root", lambda root: "")
    for name, kwargs, preset, anchor in (("gen1", {}, "rvt", "grid"), ("my_set", {}, "rvt_2024", "rvt"), ("my_set", {"window_us": 50_000}, "rvt", "label"), ("my_set", {"input": Input(preset="rvt", anchor="grid")}, "rvt", "grid")):
        with pytest.raises(KeyboardInterrupt):
            models.experiment(name, model="rvt", device="cpu", **kwargs)
        assert (seen["input"].params["preset"], seen["input"].anchor) == (preset, anchor)
