import numpy as np
import pytest
import event_vision_sdk as ue
from event_vision_sdk.transforms import Compose, Crop, Denoise, Drop, FlipX, FlipY, PolarityFlip, TimeShift

W, H = 64, 48


def events(n=20_000, seed=0):
    r = np.random.default_rng(seed)
    x = r.integers(0, W, n).astype(np.uint16)
    y = r.integers(0, H, n).astype(np.uint16)
    p = r.integers(0, 2, n).astype(np.uint8)
    t = np.cumsum(r.integers(0, 30, n)).astype(np.int64)
    return x, y, p, t


def pipe(seed=11):
    return Compose([FlipX(0.5), FlipY(0.5), Crop((48, 40)), TimeShift(2_000), PolarityFlip(0.5), Drop(0.25), Denoise(5_000)], seed=seed)


def cols(e):
    return tuple(np.asarray(getattr(e, f)) for f in "xypt")


def test_same_seed_gives_the_same_events():
    ev = events()
    a = pipe()(ev, geometry=(W, H), seed=5)
    b = pipe()(ev, geometry=(W, H), seed=5)
    c = pipe()(ev, geometry=(W, H), seed=6)
    assert all(np.array_equal(u, v) for u, v in zip(cols(a), cols(b)))
    assert len(a) != len(c) or any(not np.array_equal(u, v) for u, v in zip(cols(a), cols(c)))


def test_unseeded_calls_follow_the_pipeline_seed():
    ev = events()
    p1, p2 = pipe(3), pipe(3)
    first = [cols(p1(ev, geometry=(W, H))) for _ in range(3)]
    second = [cols(p2(ev, geometry=(W, H))) for _ in range(3)]
    for a, b in zip(first, second):
        assert all(np.array_equal(u, v) for u, v in zip(a, b))
    assert len(first[0][0]) != len(first[1][0]) or any(not np.array_equal(u, v) for u, v in zip(first[0], first[1]))


def test_every_removal_is_in_the_ledger_at_the_filter_stage():
    ev = events()
    p = pipe()
    led = ue.Ledger()
    out = p(ev, geometry=(W, H), ledger=led)
    rep = p.report
    assert [r["transform"] for r in rep] == ["FlipX", "FlipY", "Crop", "TimeShift", "PolarityFlip", "Drop", "Denoise"]
    assert len(ev[0]) - len(out) == sum(r["removed"] for r in rep)
    assert out.geometry == (48, 40)
    got = {(r.stage, r.cause): r.events.lo for r in led.records}
    assert set(s for s, _ in got) == {"Filter"}
    crop = next(r for r in rep if r["transform"] == "Crop")["removed"]
    assert got[("Filter", "OutOfGeometry")] == crop
    removed = sum(r["removed"] for r in rep if r["transform"] in ("Drop", "Denoise"))
    assert got[("Filter", "IntentionalFilter")] == removed
    own = {(r.stage, r.cause): r.events.lo for r in out.ledger.records}
    assert own == got


def test_single_transforms():
    x, y, p, t = events(500)
    f = FlipX(1.0)((x, y, p, t), geometry=(W, H))
    assert np.array_equal(np.asarray(f.x), W - 1 - x)
    s = TimeShift(100)((x, y, p, t), geometry=(W, H), seed=4)
    d = np.asarray(s.t) - t
    assert np.all(d == d[0]) and abs(int(d[0])) <= 100
    q = PolarityFlip(1.0)((x, y, p, t), geometry=(W, H))
    assert np.array_equal(np.asarray(q.p), 1 - p)
    assert len(Drop(0.0)((x, y, p, t), geometry=(W, H))) == 500
    assert len(Drop(1.0)((x, y, p, t), geometry=(W, H))) == 0


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        Drop(2.0)
    with pytest.raises(ValueError):
        Crop((0, 3))
    with pytest.raises(TypeError):
        Compose([lambda e: e])
    with pytest.raises(ValueError, match="larger than"):
        Crop((W + 1, 3))(events(10), geometry=(W, H))
