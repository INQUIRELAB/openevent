import math
from fractions import Fraction as F

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import serve, theory


def test_minimax_iou_modes_and_the_shrink_counterexample():
    assert theory.minimax_iou_2d(0, 0) == (1.0, "WW")
    assert theory.minimax_iou_2d(F(1, 2), 2, exact=True) == (F(1, 4), "SW")
    assert theory.minimax_iou_2d(2, F(1, 2), exact=True) == (F(1, 4), "WS")
    assert theory.minimax_iou_2d(F(1, 2), 2, exact=True)[0] > F(2, 9)
    iou, mode = theory.minimax_iou_2d(F(1, 3), F(1, 3), exact=True)
    assert (iou, mode) == (F(9, 16), "WW")
    with pytest.raises(ValueError):
        theory.minimax_iou_2d(-1, 0)


def test_max_safe_age_closed_forms():
    w, a = 40.0, 250.0
    assert math.isclose(theory.max_safe_age(w, 30, a, 0), math.sqrt(w / a))
    assert math.isclose(theory.max_safe_age(w, 30, a, 0, mode="fixed"), math.sqrt(2 * w / (3 * a)))
    assert theory.max_safe_age(10, 10, 0, 0) == math.inf
    t = theory.max_safe_age(32, 18, 90, 40, theta=0.5)
    iou, _ = theory.minimax_iou_2d(90 * t * t / 32, 40 * t * t / 18)
    assert math.isclose(iou, 0.5, rel_tol=1e-9)
    assert theory.minimax_iou_2d(90 * (1.01 * t) ** 2 / 32, 40 * (1.01 * t) ** 2 / 18)[0] < 0.5


def test_fresh_bits_budget_matches_the_brute_force_split():
    for u, v in [(F(1, 3), F(1, 3)), (F(5, 2), F(1, 7)), (F(7), F(3)), (F(1, 9), F(0))]:
        for theta in (F(1, 2), F(4, 5), F(9, 10)):
            grid = [max(theory.minimax_iou_2d(u / 2**k, v / 2**(b - k), exact=True)[0] for k in range(b + 1)) for b in range(20)]
            want = next(b for b, s in enumerate(grid) if s >= theta)
            got = theory.fresh_bits_budget(1, 1, u, v, 1, theta)
            assert got["bits"] == want and got["bits_x"] + got["bits_y"] == want
            assert got["iou"] >= float(theta) - 1e-12
    scope = theory.fresh_bits_budget(1, 1, F(1, 3), F(1, 3), 1, F(4, 5))
    assert scope["bits"] == 4
    assert theory.split_bits_iou(F(1, 3), F(1, 3), 3, exact=True)[0] == F(66, 83)
    assert theory.fresh_bits_budget(10, 10, 5, 5, 1, theta=1)["bits"] is None


def test_blackwell_wrap_has_19_ambiguous_displays_and_saturation_none():
    r = theory.blackwell_ambiguous_pairs()
    assert (r["displays"], r["wrap_ambiguous"], r["saturate_ambiguous"]) == (121, 19, 0)
    assert all(10 in w["display"] and min(w["display"]) > 0 for w in r["witnesses"])
    w = next(w for w in r["witnesses"] if w["display"] == (10, 1))
    assert w["collapsed"] == [0, 10]
    assert theory.blackwell_ambiguous_pairs(5, 6)["wrap_ambiguous"] == 0


def test_manski_interval_cone_bridge_and_both():
    assert theory.manski_interval_1d(0, 0, 0, 2, 1, v_max=1) == (-1.0, 1.0)
    assert theory.manski_interval_1d(0, 0, 0, 2, 1, a_max=1) == (-0.5, 0.5)
    lo, hi = theory.manski_interval_1d(0, 4, 10, 14, 12, v_max=3, a_max=2)
    assert (lo, hi) == (-2.0, 6.0)
    assert theory.manski_interval_1d(0, 0, 0, 1, 0.5) == (-math.inf, math.inf)
    with pytest.raises(ValueError):
        theory.manski_interval_1d(0, 10, 0, 1, 0.5, v_max=1)


def test_calibrate_minimax_box_shrinks_the_tight_axis():
    box, iou, mode = serve.calibrate_minimax_box((0, 0, 2, 2), 1.0, 1, 4)
    assert mode == "SW" and math.isclose(iou, 0.25)
    assert np.allclose(box, (0.5, -2.0, 1.5, 4.0))
    box, iou, mode = serve.calibrate_minimax_box((10, 10, 20, 20), 0.0, 5, 5)
    assert box == (10, 10, 20, 20) and iou == 1.0


def test_bit_deficit_scheduler_serves_never_seen_then_largest_deficit():
    s = serve.BitDeficitScheduler(4, alpha_ms=5, beta_ms=2, sensor_size=(304, 240))
    tiles = np.zeros((8, 8))
    for k in range(4):
        s.update(k, 0.0, tiles, [])
    first = s.select_batch(0.0)
    assert sorted(first) == [0, 1, 2, 3]
    busy = np.zeros((8, 8))
    busy[2:4, 2:4] = 500
    for k in range(4):
        s.update(k, 10.0, busy if k == 2 else tiles, [(76, 60, 152, 120)])
    assert s.select_batch(30.0, batch_size=1) == [2]
    entry = np.zeros((8, 8))
    entry[0, 7] = 400
    s.update(1, 40.0, entry, [(76, 60, 152, 120)])
    assert s.e_out_norm[1] == 1.0
    p = s.priorities(40.0)
    assert p[1] > p[0] and p[1] > p[3]
    with pytest.raises(ValueError):
        s.select_batch(50.0, batch_size=5)


def test_should_launch_is_causal_and_respects_the_busy_gpu():
    s = serve.BitDeficitScheduler(1, alpha_ms=8, beta_ms=0, target_iou=0.5, budget_hz=20)
    act = ue.serve.tile_activity(b"", 304, 240).counts
    assert s.should_launch(0.0, act, [])
    assert not s.should_launch(4.0, act, [])
    hot = np.full((8, 8), 50.0)
    s.set_accel(0, 1e-2)
    assert not s.should_launch(20.0, hot, [(0, 0, 0.5, 0.5)])
    assert s.should_launch(60.0, hot, [(0, 0, 0.5, 0.5)])
