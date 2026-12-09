"""Live capture. The camera itself is tested only when the caller allows it (EVENT_VISION_SDK_LIVE=1, camera lock held);
everything else goes through the same session path with a recorded file standing in for the sensor."""
import collections
import os
import sys
import time

import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import sha_array, synth_events

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the capture session is Linux only")


@pytest.fixture(scope="module")
def evt21(tmp_path_factory):
    d = tmp_path_factory.mktemp("live")
    ev = synth_events(300_000, span=3_000_000, seed=3)
    p = d / "r.raw"
    n = ue.write_raw(str(p), ev, format="evt21", header={"sensor_name": "GenX320"})
    return p, ev, n


def run(cam, **kw):
    got = [e.copy() for e in cam.stream(**kw)]
    L = cam.stop()
    return (np.concatenate(got) if got else np.empty(0, ue.EVENT_DTYPE)), L


def exact_lost(L, cause):
    return sum(r.events.lo for r in L.records if r.cause == cause and r.events.hi == r.events.lo)


def multiset_subset(sub, whole):
    c = collections.Counter(map(tuple, whole.tolist()))
    c.subtract(collections.Counter(map(tuple, sub.tolist())))
    return all(v >= 0 for v in c.values())


def test_available_never_opens_the_device(tmp_path):
    assert ue.live.available(str(tmp_path / "nothing")) is False
    f = tmp_path / "node"
    f.write_bytes(b"")
    assert ue.live.available(str(f)) is True


def test_replay_delivers_every_event_or_ledgers_it(evt21):
    p, ev, n = evt21
    got, L = run(ue.live.replay(str(p), speed=0.0), n_events=20_000)
    total = len(ev)
    assert 0 < len(got) <= total
    # every event is either delivered or counted in the ledger: delivered + exactly-counted losses = file
    assert len(got) + exact_lost(L, "BeforeTimeBase") == total
    assert multiset_subset(got, ue.read(str(p)).records)
    assert np.all(np.diff(got["t"]) >= 0)


def test_replay_waits_for_a_slow_loop(evt21):
    p, ev, n = evt21
    whole = ue.read(str(p)).records
    for speed in (0.0, 40.0):
        cam = ue.live.replay(str(p), speed=speed, max_words=64, credits=4)
        got = []
        try:
            for e in cam.stream(n_events=2_000):
                got.append(e.copy())
                time.sleep(0.001)
        except ue.ReadError:
            pass
        L = cam.stop()
        h = cam.health()
        assert (h["ended"], h["lane_lost"], h["lane_uncertain_after"]) == ("Some(SourceEnded)", "0", "None"), "REPLAY_MUST_WAIT_FOR_THE_LANE"
        assert np.array_equal(np.concatenate(got), whole)
        assert not any(r.stage == "Transport" for r in L.records)


def test_replay_never_hands_over_a_frame_the_lane_cannot_hold(tmp_path):
    p = tmp_path / "big.raw"
    ue.write_raw(str(p), synth_events(1_000_000, span=3_000_000, seed=3), format="evt21", header={"sensor_name": "GenX320"})
    whole = ue.read(str(p)).records
    cam = ue.live.replay(str(p), speed=0.0, max_words=100_000, credits=16)
    got = []
    for e in cam.stream(n_events=50_000):
        got.append(e.copy())
        time.sleep(0.002)
    cam.stop()
    h = cam.health()
    assert (h["ended"], h["lane_lost"]) == ("Some(SourceEnded)", "0") and np.array_equal(np.concatenate(got), whole), "REPLAY_MUST_WAIT_FOR_ROOM_FOR_A_WHOLE_FRAME"
    with pytest.raises(ValueError, match="cannot hold one"):
        ue.live.replay(str(p), speed=0.0, max_words=100_000, credits=8)


def test_replay_survives_a_paused_loop(evt21):
    p, ev, n = evt21
    whole = ue.read(str(p)).records
    cam = ue.live.replay(str(p), speed=0.0, max_words=64, credits=4)
    got, cut = [], None
    try:
        for i, e in enumerate(cam.stream(n_events=2_000)):
            got.append(e.copy())
            if i == 3:
                cam._test_advance_clock(0.7)
                time.sleep(0.7)
    except ue.ReadError as error:
        cut = str(error)
    cam.stop()
    h = cam.health()
    assert cut is None and sum(map(len, got)) == len(whole), ("REPLAY_MUST_SURVIVE_A_PAUSED_LOOP", cut)
    assert np.array_equal(np.concatenate(got), whole) and h["ended"] == "Some(SourceEnded)"


@pytest.fixture(scope="module")
def gapped(tmp_path_factory):
    # A 2 s forward time jump: four times the 500 ms a camera may go without a frame.
    ev = np.concatenate([synth_events(20_000, span=500_000, seed=4).records, synth_events(20_000, span=500_000, seed=5, t0=2_500_000).records])
    p = tmp_path_factory.mktemp("gap") / "gap.raw"
    ue.write_raw(str(p), ev, format="evt21", header={"sensor_name": "GenX320"})
    return p


def test_replay_waits_out_its_schedule(evt21, gapped):
    # The camera's limits (500 ms between frames, 5 s before the first) are not a replay's: its waits are scheduled.
    for p, speed in ((gapped, 1.0), (gapped, 0.1), (evt21[0], 1e-5)):
        try:
            got, L = run(ue.live.replay(str(p), speed=speed), n_events=20_000)
        except ue.ReadError as error:
            got = str(error)
        assert np.array_equal(got, ue.read(str(p)).records), ("REPLAY_MUST_WAIT_OUT_ITS_SCHEDULE", str(p), speed, len(got))
    # A stop does not wait for a slow replay's next frame (each is tens of seconds away here).
    cam = ue.live.replay(str(evt21[0]), speed=1e-4)
    assert len(next(iter(cam.stream(n_events=100)))) > 0
    t0 = time.perf_counter()
    try:
        cam.stop()
        error = None
    except RuntimeError as e:
        error = str(e)
    took = time.perf_counter() - t0
    assert error is None and cam.done and took < 5, ("REPLAY_STOP_MUST_NOT_WAIT_FOR_THE_SCHEDULE", error, took)


def test_replay_paces_across_a_clock_reset(tmp_path):
    # Two 1 s recordings back to back: the second's first TIME_HIGH steps the clock back, and the decoder opens a new epoch.
    halves = []
    for seed in (6, 7):
        q = tmp_path / f"{seed}.raw"
        ue.write_raw(str(q), synth_events(30_000, span=1_000_000, seed=seed), format="evt21", header={"sensor_name": "GenX320"})
        b = q.read_bytes()
        halves.append(b.split(b"% end\n", 1))
    p = tmp_path / "reset.raw"
    p.write_bytes(halves[0][0] + b"% end\n" + halves[0][1] + halves[1][1])
    t = ue.read(str(p)).records["t"]
    back = np.flatnonzero(np.diff(t) < 0)
    assert len(back) == 1
    want = int(t[back[0]] - t[0] + t[-1] - t[back[0] + 1])
    from _controlled_native import armed
    with armed("live.pace", block_at=0) as probe:
        got, _ = run(ue.live.replay(str(p), speed=1.0), n_events=20_000)
        values = probe.values
    assert len(got) == len(t)
    assert all(b >= a for a, b in zip(values, values[1:])) and abs(values[-1] - want) <= 2, ("REPLAY_MUST_PACE_ACROSS_EPOCHS", values[-1], want)


def test_replay_refuses_a_speed_it_cannot_schedule(evt21):
    for speed in (1e-300, 5e-324):
        try:
            ue.live.replay(str(evt21[0]), speed=speed).stop()
            raised = None
        except BaseException as e:
            raised = e
        assert type(raised) is ValueError and "larger speed" in str(raised), ("REPLAY_SPEED_MUST_BE_SCHEDULABLE", repr(raised))


@pytest.mark.parametrize("policy", ["required", "required_gap"])
def test_a_lane_cut_short_raises(evt21, policy):
    p, ev, n = evt21
    cam = ue.live.replay(str(p), speed=0.0, max_words=8, credits=1, policy=policy, backpressure=False)
    cam._test_wait_capture_end()
    got, raised = 0, None
    try:
        for e in cam.stream():
            got += len(e)
    except ue.ReadError as error:
        raised = str(error)
    L = cam.stop()
    assert 0 < got < len(ev)
    assert (raised is not None and "lane ended Full" in raised) == (policy == "required"), "REQUIRED_LANE_MUST_END_LOUDLY"
    assert raised is None or "Transport/QueueOverflow (" in raised, ("LANE_END_MUST_NAME_THE_LEDGER", raised)
    assert any(r.cause == "QueueOverflow" for r in L.records)


@pytest.mark.parametrize("cut", [dict(n_events=1_000_000), dict(n_events=7), dict(delta_t=10_000_000), dict(delta_t=1_000)])
def test_a_cut_short_stream_delivers_what_the_slicer_holds_before_raising(evt21, cut):
    p, ev, n = evt21
    def cut_short(**kw):
        cam = ue.live.replay(str(p), speed=0.0, max_words=8, credits=1, backpressure=False)
        cam._test_wait_capture_end()
        it, got, raised = cam.stream(**kw), [], None
        try:
            for e in it:
                got.append(e.copy())
        except ue.ReadError as error:
            raised = str(error)
        after = sum(map(len, it))
        cam.stop()
        return np.concatenate(got) if got else np.empty(0, ue.EVENT_DTYPE), raised, after
    whole, raised, _ = cut_short()
    got, raised_cut, after = cut_short(**cut)
    assert raised and raised_cut and "lane ended Full" in raised_cut and 0 < len(whole) < len(ev)
    assert after == 0 and np.array_equal(got, whole), ("SLICER_MUST_DRAIN_BEFORE_THE_ERROR", len(got), len(whole), after)


def test_a_lost_device_raises_with_the_ledger(evt21):
    p, ev, n = evt21
    from _controlled_native import armed
    with armed("live.vanish", block_at=20):
        cam = ue.live.replay(str(p), speed=0.0, max_words=64)
    got, raised = [], None
    try:
        for e in cam.stream(n_events=1_000):
            got.append(e.copy())
    except ue.ReadError as error:
        raised = str(error)
    cam.stop()
    got = np.concatenate(got)
    assert raised and "lane ended SourceFailed(\"the device was lost" in raised and "Ledger: " in raised, ("DEVICE_LOSS_MUST_END_LOUDLY", raised)
    whole = ue.read(str(p)).records
    assert 0 < len(got) < len(whole) and np.array_equal(got, whole[:len(got)]), len(got)


def test_a_requested_stop_ends_the_stream_quietly(evt21):
    cam = ue.live.replay(str(evt21[0]), speed=1.0)
    it = iter(cam.stream(n_events=1_000))
    next(it)
    cam.stop()
    rest = sum(map(len, it))
    assert cam.done and rest >= 0


def test_replay_loses_a_planted_frame_and_says_so(evt21):
    p, ev, n = evt21
    cam = ue.live.replay(str(p), speed=0.0, lose_frame=7)
    got, L = run(cam, delta_t=50_000)
    assert len(got) < len(ev)
    assert not cam.clean and not cam.ledger_clean
    assert not L.is_clean and L.events_lost.lo > 0
    causes = {r.cause for r in L.records}
    assert "SequenceGap" in causes
    # nothing wrong was delivered: the events that came are all events of the file
    assert multiset_subset(got, ue.read(str(p)).records)
    h = cam.health()
    assert h["clean"] == "false" and int(h["frames"]) == cam.frames


def test_replay_health_and_flags(evt21):
    p, ev, n = evt21
    cam = ue.live.replay(str(p), speed=0.0)
    assert not cam.done
    with pytest.raises(RuntimeError, match="not ended"):
        cam.ledger()
    run(cam)
    assert cam.done and cam.frames > 10
    h = cam.health()
    assert {"source", "frames", "clean", "ledger_clean", "csi2", "tail"} <= set(h)
    assert h["source"].startswith("replay ")
    assert h["csi2"] == "no receiver: a replay"
    assert not any(r.cause == "Unknown" for r in cam.ledger().records)
    assert cam.ledger_clean is cam.clean


def test_replay_speed_controls_the_pace(evt21):
    p, ev, n = evt21
    from _controlled_native import armed
    t = ue.read(str(p)).records["t"]
    span = int(t.max() - t.min())
    for speed in (0.0, 40.0, 0.5):
        with armed("live.pace", block_at=0) as probe:
            cam = ue.live.replay(str(p), speed=speed)
            run(cam, n_events=50_000)
            values = probe.values
        want = span / speed if speed else 0
        assert cam.frames >= 100
        assert all(b >= a for a, b in zip(values, values[1:])) and values[0] <= values[1] < want / 10 + 1 and abs(values[-1] - want) <= 2, "PYTHON_REPLAY_PACING_SCHEDULE"
    # The default changed from one frame per 4 ms / speed to the recording's own times (1560); pacing="frames" keeps
    # the old cadence for callers that relied on it, so its schedule is the one this test asserted before.
    for speed, period in ((0.0, 0), (40.0, 100)):
        with armed("live.pace", block_at=0) as probe:
            run(ue.live.replay(str(p), speed=speed, pacing="frames"), n_events=50_000)
            values = probe.values
        assert values[:3] == [0, period, 2 * period] and all(b - a == period for a, b in zip(values, values[1:])), "PYTHON_REPLAY_FRAME_PACING"
    with pytest.raises(ValueError, match="pacing"):
        ue.live.replay(str(p), pacing="sensor")
    # A 16ms frame period crosses the session's 5ms poll deadline. The shared
    # injected clock must advance at Pending boundaries as well as at a frame.
    cam = ue.live.replay(str(p), speed=0.25)
    got, _ = run(cam, n_events=50_000)
    assert len(got) > 0 and cam.frames >= 100


def test_replay_real_pacer_smoke(evt21):
    p, _, _ = evt21
    cam = ue.live.replay(str(p), speed=40.0)
    got, _ = run(cam, n_events=50_000)
    assert len(got) > 0 and cam.done and cam.frames >= 100


def test_replay_can_record_what_it_received(evt21, tmp_path):
    p, ev, n = evt21
    out = tmp_path / "rec.bin"
    got, L = run(ue.live.replay(str(p), speed=0.0, record=str(out)))
    assert out.stat().st_size >= n  # every payload byte, plus the end-of-frame markers the receiver adds


def test_replay_soa_layout_and_second_stream(evt21):
    p, ev, n = evt21
    cam = ue.live.replay(str(p), speed=0.0, layout="soa")
    s = cam.stream(n_events=100_000)
    first = next(s)
    assert isinstance(first, ue.Events) and first.layout == "soa"
    with pytest.raises(RuntimeError):
        cam.stream()  # a session has one lane, so one stream
    s.close()
    cam.stop()


def test_replay_context_manager_stops_the_session(evt21):
    p, ev, n = evt21
    with ue.live.replay(str(p), speed=0.0) as cam:
        next(iter(cam.stream(n_events=1000)))
    assert cam.done


def test_replay_refuses_other_formats_and_bad_arguments(tmp_path, evt21):
    other = tmp_path / "e.dat"
    ue.write_dat(str(other), synth_events(1000))
    with pytest.raises(ue.ReadError):
        ue.live.replay(str(other))
    with pytest.raises(ue.ReadError):
        ue.live.replay(str(tmp_path / "none.raw"))
    with pytest.raises(ValueError):
        ue.live.replay(str(evt21[0]), speed=-1)
    with pytest.raises(ValueError):
        ue.live.replay(str(evt21[0]), policy="sometimes")


@linux
def test_camera_refuses_receiver_counters_from_python():
    with pytest.raises(NotImplementedError):
        ue.live.Camera(csi2_regs="auto")


@linux
def test_camera_without_a_device_raises_a_read_error(tmp_path):
    with pytest.raises(ue.ReadError):
        ue.live.Camera(str(tmp_path / "video99"))


@linux
def test_camera_i2c_none_turns_register_access_off(tmp_path):
    with pytest.raises(ue.ReadError) as error:
        ue.live.Camera(str(tmp_path / "video99"), i2c="none")
    assert "i2c none" not in str(error.value), "I2C_NONE_DISABLES_REGISTER_ACCESS"


@pytest.mark.pi
@linux
@pytest.mark.skipif(os.environ.get("EVENT_VISION_SDK_LIVE") != "1", reason="set EVENT_VISION_SDK_LIVE=1 with the camera lock held")
def test_live_capture_smoke(tmp_path):
    """Five windows of the real GenX320 through the same iterator API as a file."""
    if not ue.live.available():
        pytest.skip("no /dev/video0")
    out = tmp_path / "take.raw"
    n, wins = 0, 0
    with ue.live.Camera(record=str(out)) as cam:
        s = cam.stream(delta_t=10_000)
        for ev in s:
            wins += 1
            n += len(ev)
            assert ev.dtype == ue.EVENT_DTYPE
            if len(ev):
                assert ev["x"].max() < 320 and ev["y"].max() < 320 and np.all(np.diff(ev["t"]) >= 0)
            if wins == 5:
                break
        L = cam.stop()
    assert cam.done and cam.frames > 0
    assert out.stat().st_size > 0
    assert not cam.ledger_clean  # the receiver counters are not read from Python, and the ledger says so
    print(f"\nlive smoke: windows={wins} events={n} frames={cam.frames} clean={cam.clean} lost={L.events_lost}")
