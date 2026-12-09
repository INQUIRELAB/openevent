import asyncio
import ctypes
import math
import mmap
import os
import platform
import shutil
import signal
import struct
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as ue
import openevent
from event_vision_sdk import _native

REF = Path(__file__).parent / "ref"
W, H = 1280, 720
PACKET = "event_camera_msgs/msg/EventPacket"
EVENT_PACKET_MSG = "std_msgs/Header header\nuint32 height\nuint32 width\nuint64 seq\nuint64 time_base\nstring encoding\nbool is_bigendian\nuint8[] events\n"
DVS_EVENT_MSG = "uint16 x\nuint16 y\nbuiltin_interfaces/Time ts\nbool polarity\n"
DVS_ARRAY_MSG = "std_msgs/Header header\nuint32 height\nuint32 width\ndvs_msgs/Event[] events\n"


def _compile(tmp, src, out, cxx=False, shared=False):
    cc = shutil.which("g++" if cxx else "gcc")
    if cc is None:
        pytest.skip("no C compiler")
    cmd = [cc, "-O2", "-ffp-contract=off", "-o", str(out), str(src)] + (["-shared", "-fPIC"] if shared else []) + ([] if cxx else ["-lm"])
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def _synthetic(n=300_000, dur_us=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    ev = np.zeros(n, ue.EVENT_DTYPE)
    t = rng.integers(1000, dur_us, n)
    t[t % 4096 == 0] += 1
    ev["t"] = np.sort(t)
    ev["x"] = rng.integers(0, W, n)
    ev["y"] = rng.integers(0, H, n)
    ev["p"] = rng.integers(0, 2, n)
    hot = slice(n // 3, n // 3 + 600)
    ev["x"][hot], ev["y"][hot], ev["p"][hot] = 641, 361, 1
    hot = slice(2 * n // 3, 2 * n // 3 + 40)
    ev["x"][hot], ev["y"][hot], ev["p"][hot] = 1279, 719, 0
    return ev


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    p = tmp_path_factory.mktemp("raw") / "synthetic_evt3.raw"
    ue.write_raw(str(p), _synthetic(), format="evt3", geometry=(W, H))
    return str(p)


def _all(path):
    return np.asarray(ue.read(path))


def _cat(ws):
    a = [np.asarray(w.events) for w in ws]
    return np.concatenate(a) if a else np.zeros(0, ue.EVENT_DTYPE)


def _same_events(a, b):
    return len(a) == len(b) and all(np.array_equal(a[f], b[f]) for f in ("x", "y", "p", "t"))


def test_openevent_package_and_callable_modules():
    assert callable(openevent.stream) and callable(openevent.serve)
    assert openevent.serve is ue.serve and openevent.stream is ue.stream and openevent.theory is ue.theory
    from openevent.serve import (BitDeficitScheduler, CallableBackend, OnnxBackend, PowerTelemetry, TensorRTBackend,
                                 calibrate_minimax_box, tile_activity, window_tile_activity)
    from openevent.stream import EventStreamHandle, EventWindow
    assert BitDeficitScheduler is ue.serve.BitDeficitScheduler and PowerTelemetry is ue.serve.PowerTelemetry
    for name in ("stream", "serve", "open", "read", "represent", "theory", "EVENT_DTYPE", "Events"):
        assert hasattr(openevent, name), name
    from event_vision_sdk import _universal
    assert openevent.EVENT_DTYPE == ue.EVENT_DTYPE and openevent.open is _universal.open
    code = "import sys, openevent; assert not {'asyncio', 'event_vision_sdk.stream', 'event_vision_sdk.serve'} & set(sys.modules); print(openevent.stream.__name__)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "event_vision_sdk.stream"
    assert len(ue.__all__) <= 34 and "stream" not in ue.__all__


def test_rvt_voxels_and_tiles_bit_exact_against_c_reference(raw, tmp_path):
    exe = _compile(tmp_path, REF / "evt3_prep.c", tmp_path / "evt3_prep")
    ws = list(openevent.stream(raw, window_ms=50, rvt_voxels=True))
    assert len(ws) >= 19
    ends = tmp_path / "ends.txt"
    ends.write_text("\n".join(str(w.t_end_us - 1) for w in ws) + "\n")
    subprocess.run([str(exe), raw, str(ends), str(tmp_path / "c")], check=True, capture_output=True)
    off = np.fromfile(tmp_path / "c.off", np.uint64).astype(np.int64)
    vox = np.fromfile(tmp_path / "c.vox", np.uint32)
    meta = np.fromfile(tmp_path / "c.meta", np.int64).reshape(-1, 67)
    assert len(meta) == len(ws)
    diff = 0
    for i, w in enumerate(ws):
        ref = vox[off[i]:off[i + 1]]
        diff += int(len(ref) != len(w.rvt_voxels)) + (int(np.count_nonzero(ref != w.rvt_voxels)) if len(ref) == len(w.rvt_voxels) else 0)
        assert np.array_equal(meta[i, 3:].reshape(8, 8), w.tiles.astype(np.int64))
        assert meta[i, 0] == w.n_events
    assert diff == 0
    assert int((vox >> 24).max()) == 10


@pytest.fixture(scope="module")
def cref(tmp_path_factory):
    d = tmp_path_factory.mktemp("cref")
    lib = ctypes.CDLL(str(_compile(d, REF / "bd_post_kin.cpp", d / "libbdref.so", cxx=True, shared=True)))
    lib.bd_post.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_int]
    lib.bd_kin.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]

    def post(pr, conf, nms):
        pr = np.ascontiguousarray(pr, np.float32)
        out = np.zeros((4096, 7), np.float32)
        k = lib.bd_post(pr.ctypes.data, pr.shape[0], pr.shape[1], conf, nms, out.ctypes.data, 4096)
        return out[:k].copy()

    def kin(lb, pb, lw, pw):
        e = np.zeros((1, 7), np.float32)
        a = e if lb is None or len(lb) == 0 else np.ascontiguousarray(lb, np.float32)
        b = e if pb is None or len(pb) == 0 else np.ascontiguousarray(pb, np.float32)
        res, mask = np.zeros(3), np.zeros(64, np.uint8)
        lib.bd_kin(a.ctypes.data, 0 if lb is None else len(lb), b.ctypes.data, 0 if pb is None else len(pb), int(lw), int(pw), res.ctypes.data, mask.ctypes.data)
        return float(res[0]), float(res[1]), int(res[2]), mask.reshape(8, 8).astype(bool)

    return post, kin


def _preds(rng, n=2000, c=3):
    p = np.zeros((n, 5 + c), np.float32)
    ctr = rng.uniform(0, 640, (40, 2))
    j = rng.integers(0, 40, n)
    p[:, 0] = ctr[j, 0] + rng.normal(0, 4, n)
    p[:, 1] = ctr[j, 1] * 0.56 + rng.normal(0, 4, n)
    p[:, 2:4] = rng.uniform(8, 120, (n, 2))
    p[:, 4] = rng.uniform(0, 1, n) ** 3
    p[:, 5:] = rng.uniform(0, 1, (n, c))
    p[rng.integers(0, n, 50), 4] = 0.5
    return p


def test_nms_and_kinematics_bit_exact_against_cpp_reference(cref):
    post, kin = cref
    rng = np.random.default_rng(3)
    same = total = 0
    for _ in range(40):
        p = _preds(rng)
        for conf in (0.001, 0.05, 0.3):
            a, b = post(p, conf, 0.45), _native.yolox_nms(p, conf, 0.45)
            total += 1
            same += int(a.shape == b.shape and np.array_equal(a, b))
    assert same == total
    n = 0
    for _ in range(3000):
        lb = _native.yolox_nms(_preds(rng, 300), 0.05, 0.45)[: rng.integers(0, 12)]
        pb = None if rng.random() < 0.1 else _native.yolox_nms(_preds(rng, 300), 0.05, 0.45)[: rng.integers(0, 12)]
        pw = int(rng.integers(-1, 20))
        lw = pw + int(rng.integers(0, 4))
        r, c = kin(lb, pb, lw, pw), _native.update_kinematics(lb, pb, lw, pw)
        assert r[0] == c[0] and r[1] == c[1] and r[2] == c[2] and np.array_equal(r[3], c[3])
        n += 1
    assert n == 3000


def _ref_scheduler(policy, K, speed, kin, lam_out=0.18, deadline=50.0):
    st = dict(last=[-1] * K, prev=[-1] * K, lb=[None] * K, kin=[(0.0, 0.0, 0, np.ones((8, 8), bool)) for _ in range(K)],
              ew=[None] * K, gew=None, rr=0)

    def score(om, gm, nhi, mask, lw, cw, tile, ewk, t_b):
        e_out = float(tile[mask].astype(np.float64).sum())
        if lw < 0:
            return 100.0, e_out
        tau = float(cw - lw) + (t_b * float(speed)) / 50.0
        rel = e_out / ewk if ewk > 1.0 else e_out
        rel = min(3.0, max(0.2, rel))
        if nhi == 0:
            return lam_out * rel * tau, e_out
        bits = math.log2(1.0 + (0.04 + om + 0.5 * gm) * tau)
        return bits * (1.0 + 0.15 * math.log2(1.0 + min(nhi, 16))) + lam_out * rel * tau, e_out

    def select(ready, tiles, ages, t_b, q):
        mean = max(1.0, float(np.mean([float(tiles[i].astype(np.float64).sum()) for i in range(len(ready))])))
        st["gew"] = mean if st["gew"] is None else 0.95 * st["gew"] + 0.05 * mean
        if policy in ("uniform", "full-batch"):
            order = sorted(range(len(ready)), key=lambda i: (ready[i][0] - st["rr"]) % K)
            ch = order[:q]
            st["rr"] = (ready[ch[-1]][0] + 1) % K
            return ch
        sc = []
        for i, (k, w) in enumerate(ready):
            if policy == "event-count":
                s = float(tiles[i].astype(np.float64).sum()) / st["gew"] * float((w - st["last"][k]) if st["last"][k] >= 0 else 2)
            else:
                om, gm, nhi, mask = st["kin"][k]
                if st["ew"][k] is None:
                    st["ew"][k] = max(1.0, float(tiles[i].reshape(8, 8)[mask].astype(np.float64).sum()))
                s, e_out = score(om, gm, nhi, mask, st["last"][k], w, tiles[i].reshape(8, 8), st["ew"][k], t_b)
                st["ew"][k] = 0.92 * st["ew"][k] + 0.08 * max(e_out, 1.0)
                if st["last"][k] >= 0 and w - st["last"][k] >= (7 if speed >= 2 else 14):
                    s *= 2.0
            if ages[i] + t_b > deadline:
                s *= 0.05
            sc.append((s, k, w, i))
        sc.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
        return [r[3] for r in sc[:q]]

    def commit(k, w, boxes):
        st["prev"][k], st["last"][k] = st["last"][k], w
        prev, st["lb"][k] = st["lb"][k], boxes
        if policy == "bit-deficit":
            st["kin"][k] = kin(boxes, prev, st["last"][k], st["prev"][k])

    return select, commit


@pytest.mark.parametrize("policy", ["bit-deficit", "uniform", "full-batch", "event-count"])
@pytest.mark.parametrize("speed", [1, 2])
def test_scheduler_decisions_match_reference(policy, speed, cref):
    K, steps = 9, 1500
    rng = np.random.default_rng(10 + speed)
    sel, com = _ref_scheduler(policy, K, speed, cref[1])
    rs = _native.ServeScheduler(K, policy, 50.0)
    lut = {q: 7.0 + 3.1 * q for q in range(1, K + 1)}
    nextw = [0] * K
    period = 50.0 / speed
    agree = 0
    for _ in range(steps):
        cams = sorted(rng.choice(K, int(rng.integers(1, K + 1)), replace=False).tolist())
        ready = []
        for k in cams:
            nextw[k] += int(rng.integers(1, 4))
            ready.append((k, nextw[k]))
        tiles = rng.integers(0, 3000, (len(ready), 64)).astype(np.float32)
        tiles[rng.random(len(ready)) < 0.2] = 0
        ages = rng.uniform(0, 60, len(ready))
        q = K if policy == "full-batch" else int(rng.integers(1, 4))
        q = min(q, len(ready))
        a = sel(ready, tiles, ages, lut[q], q)
        b = rs.select(np.array([k for k, _ in ready], np.int64), np.array([w for _, w in ready], np.int64), ages,
                      np.full(len(ready), period), tiles, lut[q], q)
        assert a == list(b)
        agree += 1
        for i in b:
            boxes = _native.yolox_nms(_preds(rng, 200), 0.05, 0.45)[: rng.integers(0, 8)]
            com(ready[i][0], ready[i][1], boxes)
            rs.commit(ready[i][0], ready[i][1], boxes)
    assert agree == steps


def test_scheduler_select_overhead():
    K = 9
    rng = np.random.default_rng(0)
    rs = _native.ServeScheduler(K, "bit-deficit", 50.0)
    cams, widx = np.arange(K, dtype=np.int64), np.arange(K, dtype=np.int64)
    age, per = rng.uniform(0, 20, K), np.full(K, 50.0)
    tiles = rng.integers(0, 3000, (K, 64)).astype(np.float32)
    ts = []
    for i in range(6000):
        widx += 1
        t0 = time.perf_counter_ns()
        rs.select(cams, widx, age, per, tiles, 12.0, 3)
        ts.append(time.perf_counter_ns() - t0)
    p50 = float(np.median(ts[1000:])) / 1e3
    limit = float(os.environ.get("OPENEVENT_SELECT_US_MAX", "15" if platform.machine() in ("x86_64", "AMD64") else "50"))
    print(f"select_us_p50={p50:.2f} limit={limit}")
    assert p50 < limit


def test_file_stream_windows_pacing_loop_and_async(raw):
    rec = ue.open(raw)
    it = rec.stream(delta_t=50_000, skip_empty=False)
    ref = []
    for a in it:
        ref.append((tuple(int(v) for v in it.window), np.asarray(a).copy()))
    with openevent.stream(raw, window_ms=50) as h:
        ws = list(h)
        assert h.closed
    assert len(ws) == len(ref)
    for w, (win, ev) in zip(ws, ref):
        assert (w.t_start_us, w.t_end_us) == win and _same_events(np.asarray(w.events), ev)
        assert w.source_kind == "raw" and w.tiles.shape == (8, 8) and int(w.tiles.sum()) == w.n_events
    assert _same_events(_cat(ws), _all(raw))
    t0 = time.monotonic()
    paced = list(openevent.stream(raw, window_ms=50, pace=8.0, max_windows=12))
    took = time.monotonic() - t0
    assert len(paced) == 12 and 0.8 * 11 * 0.05 / 8 <= took < 2.0
    looped = list(openevent.stream(raw, window_ms=50, loop=True, max_windows=len(ref) * 2 + 3))
    ends = [w.t_end_us for w in looped]
    assert len(looped) == len(ref) * 2 + 3 and all(b - a == 50_000 for a, b in zip(ends, ends[1:]))

    async def run():
        n = 0
        async with openevent.stream(raw, window_ms=50, max_windows=5) as h2:
            async for w in h2:
                n += w.window_idx >= 0
        return n, h2.closed

    assert asyncio.run(run()) == (5, True)


def test_windows_survive_while_the_stream_advances(raw):
    h = openevent.stream(raw, window_ms=50)
    first = next(h)
    snap = np.asarray(first.events).copy()
    rest = list(h)
    assert len(rest) > 5 and _same_events(np.asarray(first.events), snap)


def _make_ring(path, cap=1 << 12):
    ring_off = 4096 + 64 * 65536
    with open(path, "wb") as f:
        f.truncate(ring_off + cap * 16)
    fd = os.open(path, os.O_RDWR)
    m = mmap.mmap(fd, 0)
    os.close(fd)
    struct.pack_into("<IIHH", m, 0, 0x53484D45, 1, W, H)
    struct.pack_into("<QQ", m, 16, cap, ring_off)
    struct.pack_into("<I", m, 48, os.getpid())
    return m, cap, ring_off


def _publish(m, cap, ring_off, ev):
    cur = struct.unpack_from("<Q", m, 72)[0]
    new = cur + len(ev)
    struct.pack_into("<Q", m, 112, new)
    rec = np.zeros(len(ev), [("t", "<i8"), ("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("f", "u1"), ("pad", "<u2")])
    rec["t"], rec["x"], rec["y"], rec["p"] = ev["t"], ev["x"], ev["y"], ev["p"]
    buf = np.frombuffer(m, np.uint8, cap * 16, ring_off).view(rec.dtype)
    buf[(cur + np.arange(len(ev))) & (cap - 1)] = rec
    struct.pack_into("<Q", m, 80, time.monotonic_ns() // 1000)
    struct.pack_into("<Q", m, 104, new)
    struct.pack_into("<Q", m, 72, new)
    struct.pack_into("<I", m, 120, struct.unpack_from("<I", m, 120)[0] + 1)


def _active(m):
    return struct.unpack_from("<I", m, 128)[0]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the live ring is Linux shared memory")
def test_shm_ring_reader_windows_drops_and_clean_unregister(tmp_path):
    path = str(tmp_path / "ring.shm")
    m, cap, ro = _make_ring(path)
    ev = np.zeros(2000, ue.EVENT_DTYPE)
    ev["t"] = np.arange(2000) * 100
    ev["x"], ev["y"], ev["p"] = np.arange(2000) % W, np.arange(2000) % H, np.arange(2000) % 2
    _publish(m, cap, ro, ev)
    assert openevent.stream.source_kind(path) == "shm"
    h = openevent.stream(path, window_ms=50, start_at="earliest", rvt_voxels=True, timeout_ms=30)
    assert _active(m) == 1 and h.source_kind == "shm"
    ws = [next(h) for _ in range(3)]
    assert [(w.t_start_us, w.n_events) for w in ws] == [(0, 500), (50_000, 500), (100_000, 500)]
    assert all(w.rvt_voxels is not None and w.handoff_us >= 0 for w in ws)
    assert _same_events(_cat(ws), ev[:1500])
    more = np.zeros(cap + 500, ue.EVENT_DTYPE)
    more["t"] = 300_000 + np.arange(cap + 500) * 10
    _publish(m, cap, ro, more)
    w = next(h)
    assert w.t_start_us == 150_000
    while w.t_end_us <= 300_000:
        w = next(h)
    assert h.stats()["dropped_events"] == 500
    h.close()
    assert _active(m) == 0 and struct.unpack_from("<I", m, 192)[0] == 0
    info = _native.shm_info(path)
    assert info["active_readers"] == 0


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the live ring is Linux shared memory")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_shm_reader_slot_is_released_after_signal(tmp_path, sig):
    path = str(tmp_path / "ring.shm")
    m, cap, ro = _make_ring(path)
    ev = np.zeros(10, ue.EVENT_DTYPE)
    ev["t"] = np.arange(10) * 100_000
    _publish(m, cap, ro, ev)
    code = textwrap.dedent(f"""
        import time, openevent
        h = openevent.stream({path!r}, start_at="earliest", timeout_ms=20)
        next(h)
        print("ready", flush=True)
        time.sleep(60)
    """)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    assert _active(m) == 1
    os.kill(p.pid, sig)
    p.wait(timeout=20)
    if sig == signal.SIGTERM:
        assert _active(m) == 0
    else:
        h = openevent.stream(path, timeout_ms=20)
        assert _active(m) == 1
        h.close()
        assert _active(m) == 0


def _packets(raw, size=4096):
    return list(openevent.stream.evt3_packets(raw, packet_bytes=size))


def test_ros2_event_packet_cdr_roundtrip_is_event_exact(raw):
    pk = _packets(raw)
    d = _native.decode_event_packet_cdr(pk[1][1])
    assert (d["encoding"], d["width"], d["height"], d["seq"]) == ("evt3", W, H, 1)
    dec = _native.Ros2EventDecoder(PACKET, window_us=50_000)
    got = [dec.decode(b) for _, b in pk]
    assert _same_events(np.concatenate(got).view(ue.EVENT_DTYPE), _all(raw))


@pytest.mark.parametrize("compression", ["none", "zstd", "lz4"])
def test_ros2_mcap_bag_streams_event_exact(raw, tmp_path, compression):
    bag = tmp_path / f"ev_{compression}.mcap"
    openevent.stream.write_ros2_mcap(bag, "/cam/events", PACKET, _packets(raw), compression=compression)
    assert openevent.stream.source_kind(str(bag)) == "ros2_mcap"
    ws = list(openevent.stream(str(bag), window_ms=50, rvt_voxels=True))
    assert all(w.source_kind == "ros2_mcap" for w in ws) and (ws[0].width, ws[0].height) == (W, H)
    assert _same_events(_cat(ws), _all(raw))
    ref = list(openevent.stream(raw, window_ms=50, rvt_voxels=True))
    by = {w.t_start_us: w for w in ref}
    matched = 0
    for w in ws:
        if w.n_events and w.t_start_us in by:
            assert np.array_equal(w.rvt_voxels, by[w.t_start_us].rvt_voxels)
            matched += 1
    assert matched >= len(ref) - 2


def test_ros2_db3_bag_streams_event_exact(raw, tmp_path):
    bag = tmp_path / "ev.db3"
    openevent.stream.write_ros2_db3(str(bag), "/cam/events", PACKET, _packets(raw))
    assert openevent.stream.source_kind(str(bag)) == "ros2_db3"
    ws = list(openevent.stream(str(bag), window_ms=50))
    assert _same_events(_cat(ws), _all(raw))


def _typestore():
    rb = pytest.importorskip("rosbags.typesys")
    ts = rb.get_typestore(rb.Stores.ROS2_HUMBLE)
    types = {}
    types.update(rb.get_types_from_msg(EVENT_PACKET_MSG, PACKET))
    types.update(rb.get_types_from_msg(DVS_EVENT_MSG, "dvs_msgs/msg/Event"))
    types.update(rb.get_types_from_msg(DVS_ARRAY_MSG, "dvs_msgs/msg/EventArray"))
    ts.register(types)
    return ts


def test_cdr_interoperates_with_an_independent_ros2_serializer(raw):
    ts = _typestore()
    Header, Time = ts.types["std_msgs/msg/Header"], ts.types["builtin_interfaces/msg/Time"]
    payload = open(raw, "rb").read()[-6000:-1000]
    payload = payload[: len(payload) & ~1]
    mine = _native.encode_event_packet_cdr(payload, "evt3", W, H, 42, 7, 1_700_000_000_123_456_789, "cam0")
    m = ts.deserialize_cdr(mine, PACKET)
    assert (m.height, m.width, m.seq, m.time_base, m.encoding, m.header.frame_id) == (H, W, 42, 7, "evt3", "cam0")
    assert bytes(m.events) == payload and m.header.stamp.sec == 1_700_000_000 and m.header.stamp.nanosec == 123_456_789
    theirs = ts.serialize_cdr(ts.types[PACKET](header=Header(stamp=Time(sec=5, nanosec=6), frame_id="f"), height=H, width=W, seq=3,
                                               time_base=0, encoding="evt3", is_bigendian=False, events=np.frombuffer(payload, np.uint8)), PACKET)
    d = _native.decode_event_packet_cdr(bytes(theirs))
    assert d["events"] == payload and d["seq"] == 3 and d["stamp_ns"] == 5_000_000_006
    Ev = ts.types["dvs_msgs/msg/Event"]
    ev = _all(raw)[:5000]
    msg = ts.types["dvs_msgs/msg/EventArray"](header=Header(stamp=Time(sec=0, nanosec=0), frame_id=""), height=H, width=W,
                                               events=[Ev(x=int(e["x"]), y=int(e["y"]), ts=Time(sec=int(e["t"]) // 1_000_000, nanosec=int(e["t"]) % 1_000_000 * 1000),
                                                          polarity=bool(e["p"])) for e in ev])
    dec = _native.Ros2EventDecoder("dvs_msgs/msg/EventArray")
    got = dec.decode(bytes(ts.serialize_cdr(msg, "dvs_msgs/msg/EventArray"))).view(ue.EVENT_DTYPE)
    assert _same_events(got, ev)
    back = ts.deserialize_cdr(_native.encode_event_array_cdr(ev.view(np.uint64), W, H), "dvs_msgs/msg/EventArray")
    assert len(back.events) == len(ev) and all(int(b.x) == int(e["x"]) and bool(b.polarity) == bool(e["p"]) and
                                               b.ts.sec * 1_000_000 + b.ts.nanosec // 1000 == int(e["t"]) for b, e in zip(back.events, ev))


def test_mcap_bag_written_by_an_independent_ros2_writer(raw, tmp_path):
    ts = _typestore()
    rosbag2 = pytest.importorskip("rosbags.rosbag2")
    plugin = getattr(getattr(rosbag2, "StoragePlugin", None), "MCAP", None)
    if plugin is None:
        pytest.skip("this rosbags has no MCAP writer")
    Header, Time = ts.types["std_msgs/msg/Header"], ts.types["builtin_interfaces/msg/Time"]
    out = tmp_path / "bag"
    with rosbag2.Writer(out, version=8, storage_plugin=plugin) as wr:
        conn = wr.add_connection("/cam/events", PACKET, typestore=ts)
        for i, (stamp, data) in enumerate(_packets(raw)):
            d = _native.decode_event_packet_cdr(data)
            msg = ts.types[PACKET](header=Header(stamp=Time(sec=0, nanosec=i), frame_id=""), height=H, width=W, seq=i, time_base=0,
                                   encoding="evt3", is_bigendian=False, events=np.frombuffer(d["events"], np.uint8))
            wr.write(conn, 1000 + i, ts.serialize_cdr(msg, PACKET))
    assert openevent.stream.source_kind(str(out)) == "ros2_mcap"
    assert _same_events(_cat(openevent.stream(str(out), window_ms=50)), _all(raw))


def _fake_detector(cams, windows):
    out = []
    for k, w in zip(cams, windows):
        p = np.zeros((4, 8), np.float32)
        p[:, 0], p[:, 1], p[:, 2], p[:, 3] = 100 + 40 * k + w.window_idx % 7, 200, 60, 50
        p[:, 4] = min(0.99, w.n_events / 20000.0)
        p[:, 5] = 0.9
        out.append(p)
    return out


@pytest.mark.parametrize("policy", ["bit-deficit", "uniform", "full-batch", "event-count"])
def test_serve_end_to_end_causal_for_every_policy(raw, policy):
    seen = []
    be = openevent.serve.CallableBackend(_fake_detector, lut_ms={q: 2.0 + q for q in range(1, 10)})
    r = openevent.serve(be, [raw, raw, raw], policy=policy, pace=4.0, window_ms=50, telemetry=True,
                        on_batch=lambda b: seen.append(b["q"]))
    s = r.summary
    assert s["policy"] == policy and s["n_cameras"] == 3 and s["served"] > 0 and len(seen) == s["batches"]
    assert s["causal_violations"] == 0 and s["window_order_violations"] == 0 and s["clock_rewinds"] == 0
    assert s["finish_strictly_increasing"] and s["dropped_events"] == 0
    assert s["windows_closed"] == sum(c["windows_closed"] for c in s["cameras"]) > 3 * 15
    assert s["served"] + s["superseded"] + s["expired"] + s["unserved_at_shutdown"] == s["windows_closed"] and s["window_conservation"]
    assert s["q_cap"] == (3 if policy == "full-batch" else max(q for q in range(1, 4) if 2.0 + q <= 25.0))
    assert s["telemetry"]["source"] in ("ina3221", "nvml", "unavailable")
    assert s["select_us_p50"] is not None and s["lat_p50_ms"] is not None
    assert len(r.served) == s["served"] and len(r.boxes) == s["served"]
    assert "ServeResult(" in repr(r) and r.to_json().startswith("{")


def test_serve_accepts_model_files_and_reports_bad_ones(raw, tmp_path):
    with pytest.raises(ValueError):
        openevent.serve(str(tmp_path / "model.bin"), [raw])
    with pytest.raises(ValueError):
        openevent.serve(_fake_detector, [raw], policy="fastest")


def _onnx_model(path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    base = np.zeros((1, 2, 8), np.float32)
    base[0, :, :4] = [[100, 100, 40, 40], [300, 200, 50, 30]]
    base[0, :, 4], base[0, :, 5] = 0.9, 0.8
    nodes = [
        helper.make_node("ReduceSum", ["x", "axes"], ["s"], keepdims=0),
        helper.make_node("Unsqueeze", ["s", "ax1"], ["s1"]),
        helper.make_node("Add", ["h", "s1"], ["h_out"]),
        helper.make_node("Unsqueeze", ["s1", "ax2"], ["s2"]),
        helper.make_node("Mul", ["s2", "zero"], ["z"]),
        helper.make_node("Add", ["base", "z"], ["preds"]),
    ]
    inits = [helper.make_tensor("axes", TensorProto.INT64, [3], [1, 2, 3]), helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
             helper.make_tensor("ax2", TensorProto.INT64, [1], [2]), helper.make_tensor("zero", TensorProto.FLOAT, [1, 1, 1], [0.0]),
             helper.make_tensor("base", TensorProto.FLOAT, [1, 2, 8], base.reshape(-1).tolist())]
    g = helper.make_graph(nodes, "rvt_probe",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 20, 384, 640]), helper.make_tensor_value_info("h", TensorProto.FLOAT, ["B", 4])],
                          [helper.make_tensor_value_info("preds", TensorProto.FLOAT, ["B", 2, 8]), helper.make_tensor_value_info("h_out", TensorProto.FLOAT, ["B", 4])],
                          inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    onnx.save(m, path)
    return path


def test_serve_onnx_backend_keeps_state_per_camera(raw, tmp_path):
    pytest.importorskip("onnxruntime")
    model = _onnx_model(str(tmp_path / "probe.onnx"))
    be = openevent.serve.OnnxBackend(model, 2, providers=["CPUExecutionProvider"])
    assert be.needs_rvt and be.states == [("h", "h_out")]
    expect = np.zeros(2)

    def on_batch(b):
        for k, w in zip(b["cameras"], b["windows"]):
            expect[k] += float((w.rvt_voxels >> 24).astype(np.float64).sum())

    be.lut_ms = {1: 5.0, 2: 8.0}
    r = openevent.serve(be, [raw, raw], policy="bit-deficit", pace=6.0, max_windows=8, on_batch=on_batch)
    assert r.summary["served"] > 0 and r.summary["causal_violations"] == 0
    for k in range(2):
        assert np.allclose(be.state[k]["h"], expect[k])
    assert all(len(b) == 2 for b in r.boxes)


def test_power_telemetry_reports_its_source():
    t = openevent.serve.PowerTelemetry(period_s=0.01)
    with t:
        time.sleep(0.05)
    s = t.summary()
    assert s["source"] in ("ina3221", "nvml", "unavailable") and s["samples"] >= 2
    if s["source"] == "ina3221":
        assert "VDD_IN" in s["rails"] and s["rails"]["VDD_IN"]["mean_w"] > 0


def _evt3_words(ev):
    t = ev["t"].astype(np.int64)
    w = np.empty((len(ev), 4), np.uint16)
    w[:, 0] = 0x8000 | ((t >> 12) & 0xFFF)
    w[:, 1] = 0x6000 | (t & 0xFFF)
    w[:, 2] = ev["y"].astype(np.uint16) & 0x7FF
    w[:, 3] = 0x2000 | (ev["x"].astype(np.uint16) & 0x7FF) | (ev["p"].astype(np.uint16) << 11)
    return w.reshape(-1).astype("<u2").tobytes()


@pytest.fixture(scope="module")
def raw_abs(tmp_path_factory):
    p = tmp_path_factory.mktemp("rawabs") / "synthetic_evt3_late_base.raw"
    ev = _synthetic(n=200_000, dur_us=600_000, seed=5)
    ev["t"] += 666 * 4096 + 777
    head = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% geometry 1280x720\n% end\n"
    p.write_bytes(head + _evt3_words(ev))
    return str(p), ev


def _c_windows(exe, raw, ws, tmp_path):
    ends = tmp_path / "ends_abs.txt"
    ends.write_text("\n".join(str(w.t_end_us - 1) for w in ws) + "\n")
    subprocess.run([str(exe), raw, str(ends), str(tmp_path / "a")], check=True, capture_output=True)
    off = np.fromfile(tmp_path / "a.off", np.uint64).astype(np.int64)
    vox = np.fromfile(tmp_path / "a.vox", np.uint32)
    meta = np.fromfile(tmp_path / "a.meta", np.int64).reshape(-1, 67)
    return off, vox, meta


@pytest.mark.parametrize("keep", [True, False])
def test_absolute_time_base_matches_c_reference_on_late_first_time_high(raw_abs, tmp_path, keep):
    raw, ev = raw_abs
    exe = _compile(tmp_path, REF / "evt3_prep.c", tmp_path / "evt3_prep")
    ws = list(openevent.stream(raw, window_ms=50, rvt_voxels=True, time_base="absolute", keep_events=keep))
    assert len(ws) >= 12 and ws[0].t_start_us == (int(ev["t"][0]) // 50_000) * 50_000
    off, vox, meta = _c_windows(exe, raw, ws, tmp_path)
    assert len(meta) == len(ws)
    for i, w in enumerate(ws):
        assert np.array_equal(vox[off[i]:off[i + 1]], w.rvt_voxels)
        assert np.array_equal(meta[i, 3:].reshape(8, 8), w.tiles.astype(np.int64))
        assert meta[i, 0] == w.n_events
    assert sum(w.n_events for w in ws) == len(ev)
    if keep:
        assert _same_events(_cat(ws), ev)
    else:
        assert all(len(w.events) == 0 for w in ws)
    rel = list(openevent.stream(raw, window_ms=50, max_windows=3))
    shift = int(np.asarray(ue.read(raw, time_base="absolute"))["t"][0]) - int(np.asarray(ue.read(raw))["t"][0])
    assert shift > 0 and shift % 4096 == 0 and rel[0].t_start_us < ws[0].t_start_us
    with pytest.raises(ValueError):
        openevent.stream(raw, time_base="sensor")


def test_keep_events_false_matches_full_windows_for_files_and_bags(raw, tmp_path):
    full = list(openevent.stream(raw, window_ms=50, rvt_voxels=True))
    lean = list(openevent.stream(raw, window_ms=50, rvt_voxels=True, keep_events=False))
    assert len(full) == len(lean)
    for a, b in zip(full, lean):
        assert (a.t_start_us, a.t_end_us, a.n_events) == (b.t_start_us, b.t_end_us, b.n_events) and len(b.events) == 0
        assert np.array_equal(a.tiles, b.tiles) and np.array_equal(a.rvt_voxels, b.rvt_voxels)
    h = openevent.stream(raw, window_ms=50, keep_events=False)
    assert h._src.reader == "native-evt3"
    looped = list(openevent.stream(raw, window_ms=50, loop=True, keep_events=False, max_windows=len(full) * 2 + 3))
    ends = [w.t_end_us for w in looped]
    assert all(b - a == 50_000 for a, b in zip(ends, ends[1:]))
    assert sum(w.n_events for w in looped[:len(full)]) == sum(w.n_events for w in full)
    bag = tmp_path / "lean.mcap"
    openevent.stream.write_ros2_mcap(bag, "/cam/events", PACKET, _packets(raw), compression="zstd")
    bf = list(openevent.stream(str(bag), window_ms=50, rvt_voxels=True))
    bl = list(openevent.stream(str(bag), window_ms=50, rvt_voxels=True, keep_events=False))
    assert [w.n_events for w in bf] == [w.n_events for w in bl] and all(len(w.events) == 0 for w in bl)
    assert all(np.array_equal(a.rvt_voxels, b.rvt_voxels) for a, b in zip(bf, bl))


def test_timeout_flush_never_makes_later_events_late(raw):
    pk = _packets(raw, size=2048)
    dec = _native.Ros2EventDecoder(PACKET, window_us=50_000, time_base="relative")
    got, partial = [], 0
    for i, (_, b) in enumerate(pk):
        dec.push(b)
        while (r := dec.pop_window()) is not None:
            got.append(np.asarray(r[0]).view(ue.EVENT_DTYPE))
        if i % 3 == 1:
            r = dec.flush_timeout()
            partial += int(r[6])
            got.append(np.asarray(r[0]).view(ue.EVENT_DTYPE))
    dec.finish()
    while (r := dec.pop_window()) is not None:
        got.append(np.asarray(r[0]).view(ue.EVENT_DTYPE))
    assert partial > 10 and dec.stats()["late_events"] == 0
    assert _same_events(np.concatenate(got), _all(raw))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the live ring is Linux shared memory")
def test_shm_drain_to_latest_and_lean_windows(tmp_path):
    path = str(tmp_path / "ring.shm")
    m, cap, ro = _make_ring(path)
    ev = np.zeros(3000, ue.EVENT_DTYPE)
    ev["t"] = np.arange(3000) * 50
    ev["x"], ev["y"] = np.arange(3000) % W, np.arange(3000) % H
    _publish(m, cap, ro, ev)
    h = openevent.stream(path, window_ms=50, start_at="earliest", rvt_voxels=True, timeout_ms=30, keep_events=False)
    assert h.drain_to_latest() == 3000
    more = np.zeros(2000, ue.EVENT_DTYPE)
    more["t"] = 1_000_000 + np.arange(2000) * 50
    _publish(m, cap, ro, more)
    w = next(h)
    assert (w.t_start_us, w.n_events, len(w.events)) == (1_000_000, 1000, 0) and w.rvt_voxels is not None
    st = h.stats()
    assert st["dropped_events"] == 0 and st["drained_events"] == 3000 and st["keep_events"] is False
    h.close()
    assert _active(m) == 0


def test_serve_opens_lean_cameras_from_specs_after_calibration(raw):
    seen = []

    def det(cams, windows):
        seen.extend((len(w.events), w.n_events) for w in windows)
        return _fake_detector(cams, windows)

    be = openevent.serve.CallableBackend(det, lut_ms={q: 2.0 + q for q in range(1, 10)}, needs_events=False)
    r = openevent.serve(be, [{"source": raw, "loop": True}, raw], policy="bit-deficit", pace=4.0, window_ms=50, duration_s=1.5)
    s = r.summary
    assert s["served"] > 0 and s["keep_events"] is False and s["threads_joined"] and s["causal_violations"] == 0
    assert all(e == 0 for e, _ in seen) and sum(n for _, n in seen) > 0
    assert s["handoff_us_p50"] is not None and s["cameras"][0]["source"]["loops"] >= 1


def test_ros2_topic_close_releases_subscription_and_reopens():
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("std_msgs.msg")
    from std_msgs.msg import UInt8MultiArray
    topic = f"/oe_test_{os.getpid()}/events"
    ctx = rclpy.Context()
    rclpy.init(context=ctx)
    node = rclpy.create_node(f"oe_test_pub_{os.getpid()}", context=ctx)
    pub = node.create_publisher(UInt8MultiArray, topic, 10)

    def subs(want, limit=10.0):
        t0 = time.monotonic()
        while pub.get_subscription_count() != want and time.monotonic() - t0 < limit:
            time.sleep(0.05)
        return pub.get_subscription_count()

    try:
        for _ in range(2):
            h = openevent.stream(f"ros2://{topic}", window_ms=50, timeout_ms=50)
            assert subs(1) == 1
            h.close()
            st = h.stats()["source"]
            assert st["closed"] and not st["spin_alive"] and not h._src.ctx.ok()
            assert subs(0) == 0
    finally:
        node.destroy_node()
        rclpy.shutdown(context=ctx)


def _fds_to(path):
    real = os.path.realpath(path)
    n = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            n += os.readlink(f"/proc/self/fd/{fd}") == real
        except OSError:
            pass
    return n


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts descriptors through /proc")
def test_db3_closes_its_file_and_reads_from_other_threads(raw, tmp_path):
    bag = tmp_path / "ev.db3"
    openevent.stream.write_ros2_db3(str(bag), "/cam/events", PACKET, _packets(raw))
    h = openevent.stream(str(bag), window_ms=50)
    next(h)
    assert _fds_to(bag) == 1
    h.close()
    assert _fds_to(bag) == 0
    whole = list(openevent.stream(str(bag), window_ms=50))
    assert _fds_to(bag) == 0 and _same_events(_cat(whole), _all(raw))

    async def run():
        got = []
        async with openevent.stream(str(bag), window_ms=50) as h2:
            async for w in h2:
                got.append(np.asarray(w.events).copy())
        return got, h2.closed

    got, closed = asyncio.run(run())
    assert closed and _fds_to(bag) == 0 and _same_events(np.concatenate(got), _all(raw))
    be = openevent.serve.CallableBackend(_fake_detector, lut_ms={q: 2.0 + q for q in range(1, 10)})
    r = openevent.serve(be, [str(bag), raw], policy="bit-deficit", pace=4.0, window_ms=50)
    s = r.summary
    assert s["cameras"][0]["error"] is None and s["cameras"][0]["windows_closed"] >= 15
    assert s["cameras"][0]["source_kind"] == "ros2_db3" and s["cameras"][0]["served"] > 0 and _fds_to(bag) == 0


@pytest.mark.parametrize("compression", ["lz4", "zstd"])
def test_split_mcap_bag_folder_keeps_one_decoder_across_files(raw, tmp_path, compression):
    pk = _packets(raw, size=3000)
    one = tmp_path / "one.mcap"
    openevent.stream.write_ros2_mcap(one, "/cam/events", PACKET, pk, compression=compression)
    bag = tmp_path / "bag"
    bag.mkdir()
    cuts = [0, len(pk) // 3 + 1, 2 * len(pk) // 3 + 1, len(pk)]
    names = ["take_2.mcap", "take_10.mcap", "take_11.mcap"]
    for name, a, b in zip(names, cuts, cuts[1:]):
        openevent.stream.write_ros2_mcap(bag / name, "/cam/events", PACKET, pk[a:b], compression=compression)
    (bag / "metadata.yaml").write_text("rosbag2_bagfile_information:\n  version: 5\n  storage_identifier: mcap\n  relative_file_paths:\n"
                                       + "".join(f"    - {n}\n" for n in names) + "  duration:\n    nanoseconds: 1\n")
    assert openevent.stream.source_kind(str(bag)) == "ros2_mcap"
    ws1 = list(openevent.stream(str(one), window_ms=50, rvt_voxels=True))
    h = openevent.stream(str(bag), window_ms=50, rvt_voxels=True)
    ws = list(h)
    a, b = _cat(ws), _cat(ws1)
    assert len(a) == len(b) == len(_all(raw)) and _same_events(a, b) and _same_events(a, _all(raw))
    assert int(np.count_nonzero(np.diff(a["t"]) < 0)) == 0
    assert [(w.t_start_us, w.t_end_us, w.n_events) for w in ws] == [(w.t_start_us, w.t_end_us, w.n_events) for w in ws1]
    assert all(np.array_equal(x.rvt_voxels, y.rvt_voxels) for x, y in zip(ws, ws1))
    st = h.stats()["source"]
    assert st["files_opened"] == 3 and st["late_events"] == 0 and st["clock_resets"] == 0
    assert [os.path.basename(f) for f in st["files"]] == names


def test_late_events_never_enter_a_window_they_do_not_belong_to():
    ev = np.zeros(3, ue.EVENT_DTYPE)
    ev["t"] = [10, 60_000, 49_999]
    ev["x"], ev["y"], ev["p"] = [1, 2, 3], [4, 5, 6], [1, 0, 1]
    msg = _native.encode_event_array_cdr(ev.view(np.uint64), W, H)
    dec = _native.Ros2EventDecoder("dvs_msgs/msg/EventArray", window_us=50_000)
    dec.push(msg)
    dec.finish()
    wins = []
    while (r := dec.pop_window()) is not None:
        wins.append((int(r[3]), int(r[4]), np.asarray(r[0]).view(ue.EVENT_DTYPE).copy()))
    assert dec.stats()["late_events"] == 1
    assert [(a, b, list(e["t"])) for a, b, e in wins] == [(0, 50_000, [10]), (50_000, 100_000, [60_000])]
    assert all(((e["t"] >= a) & (e["t"] < b)).all() for a, b, e in wins)


def test_dvs_event_arrays_honour_the_time_base(tmp_path):
    ev = np.zeros(4, ue.EVENT_DTYPE)
    ev["t"] = [10, 20, 50_015, 90_000]
    msg = _native.encode_event_array_cdr(ev.view(np.uint64), W, H)
    rel = _native.Ros2EventDecoder("dvs_msgs/msg/EventArray", time_base="relative").decode(msg).view(ue.EVENT_DTYPE)
    ab = _native.Ros2EventDecoder("dvs_msgs/msg/EventArray", time_base="absolute").decode(msg).view(ue.EVENT_DTYPE)
    assert list(rel["t"]) == [0, 10, 50_005, 89_990] and list(ab["t"]) == [10, 20, 50_015, 90_000]
    bag = tmp_path / "dvs.mcap"
    msgs = [(0, _native.encode_event_array_cdr(ev[:2].view(np.uint64), W, H)), (1, _native.encode_event_array_cdr(ev[2:].view(np.uint64), W, H))]
    openevent.stream.write_ros2_mcap(bag, "/dvs/events", "dvs_msgs/msg/EventArray", msgs)
    first = {tb: next(iter(openevent.stream(str(bag), window_ms=50, time_base=tb))) for tb in ("relative", "absolute")}
    assert int(first["relative"].events["t"][0]) == 0 and first["relative"].t_start_us == 0
    assert int(first["absolute"].events["t"][0]) == 10


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the live ring is Linux shared memory")
@pytest.mark.parametrize("sig,timeout_ms", [(signal.SIGTERM, 350), (signal.SIGTERM, 5000), (signal.SIGINT, 5000)])
def test_signal_while_waiting_on_an_idle_ring_exits_promptly_and_frees_the_slot(tmp_path, sig, timeout_ms):
    path = str(tmp_path / "ring.shm")
    m, cap, ro = _make_ring(path)
    code = textwrap.dedent(f"""
        import signal, openevent
        signal.signal(signal.SIGINT, signal.default_int_handler)
        h = openevent.stream({path!r}, timeout_ms={timeout_ms})
        print("ready", flush=True)
        while True:
            next(h)
    """)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert p.stdout.readline().strip() == "ready"
    time.sleep(0.3)
    assert _active(m) == 1
    t0 = time.monotonic()
    os.kill(p.pid, sig)
    try:
        rc = p.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        pytest.fail(f"the reader ignored {sig!r} for more than 1 s")
    took = time.monotonic() - t0
    assert took < 1.0 and _active(m) == 0 and struct.unpack_from("<I", m, 192)[0] == 0
    assert rc == -sig if sig == signal.SIGTERM else rc in (-sig, 1)


def test_serve_counts_every_closed_window_exactly_once(raw):
    def slow(cams, windows):
        time.sleep(0.03)
        return _fake_detector(cams, windows)

    be = openevent.serve.CallableBackend(slow, lut_ms={q: 30.0 for q in range(1, 10)})
    r = openevent.serve(be, [raw, raw, raw], policy="bit-deficit", pace=4.0, window_ms=50, deadline_ms=50.0, q_cap=1)
    s = r.summary
    assert s["served"] > 0 and s["superseded"] > 0
    for c in s["cameras"]:
        assert c["served"] + c["superseded"] + c["expired"] + c["unserved_at_shutdown"] == c["windows_closed"]
    assert s["served"] + s["superseded"] + s["expired"] + s["unserved_at_shutdown"] == s["windows_closed"] and s["window_conservation"]


def test_serve_calibrates_on_each_camera_geometry(raw, tmp_path):
    small = tmp_path / "gen1_like_304x240.raw"
    ev = _synthetic(n=60_000, seed=3)
    ev["x"] %= 304
    ev["y"] %= 240
    ue.write_raw(str(small), ev, format="evt3", geometry=(304, 240))
    want = {0: (304, 240), 1: (W, H)}
    seen = []

    def det(cams, windows):
        for k, w in zip(cams, windows):
            seen.append((k, w.source_kind, w.width, w.height))
            if (w.width, w.height) != want[k]:
                raise ValueError(f"events come from a {w.width}x{w.height} sensor; this model takes {want[k][0]}x{want[k][1]}")
        return _fake_detector(cams, windows)

    be = openevent.serve.CallableBackend(det)
    r = openevent.serve(be, [str(small), raw], pace=4.0, window_ms=50, max_windows=6)
    s = r.summary
    lut = [x for x in seen if x[1] == "lut"]
    assert {(k, w, h) for k, _, w, h in lut} == {(0, 304, 240), (1, W, H)}
    assert s["served"] > 0 and all(c.get("error") is None for c in s["cameras"])
    assert {(k, w, h) for k, kind, w, h in seen if kind != "lut"} <= {(0, 304, 240), (1, W, H)}
    one = []
    openevent.serve.measure_lut(openevent.serve.CallableBackend(lambda cs, ws: one.extend((w.width, w.height) for w in ws) or _fake_detector(cs, ws)),
                                1, reps=1, warm=0, sensor_wh=(304, 240))
    assert one == [(304, 240)]
    from openevent.models._adapters import Detections
    d = Detections(np.array([[1, 2, 30, 40]], np.float32), np.array([0.8], np.float32), np.array([1]), ("car", "ped"), 50_000, 50_000, 50_000, 0.0)
    rb = openevent.serve.CallableBackend(lambda cs, ws: [d for _ in ws], outputs="boxes")
    assert np.array_equal(rb.infer([0], [None])[0][0], np.array([[1, 2, 30, 40, 1, 0.8, 1]], np.float32))
    bad = openevent.serve.CallableBackend(lambda cs, ws: [np.zeros((2, 6), np.float32) for _ in ws], outputs="boxes")
    with pytest.raises(ValueError, match="6 columns"):
        bad.infer([0], [None])
    dflt = []
    openevent.serve.measure_lut(openevent.serve.CallableBackend(lambda cs, ws: dflt.extend((w.width, w.height) for w in ws) or _fake_detector(cs, ws)),
                                1, reps=1, warm=0)
    assert dflt == [(W, H)]


def test_rosbag2_metadata_inline_and_block_file_lists(tmp_path):
    from event_vision_sdk.stream import _metadata_order
    cases = {
        "rosbag2_bagfile_information:\n  relative_file_paths: [take_10.mcap, take_2.mcap]\n  duration:\n    nanoseconds: 1\n": ["take_10.mcap", "take_2.mcap"],
        "rosbag2_bagfile_information:\n  relative_file_paths: ['a/take_10.mcap', \"take_2.mcap\"]  # inline\n": ["take_10.mcap", "take_2.mcap"],
        "rosbag2_bagfile_information:\n  relative_file_paths: [take_10.mcap,\n    take_2.mcap,\n    take_1.mcap]\n  version: 5\n": ["take_10.mcap", "take_2.mcap", "take_1.mcap"],
        "rosbag2_bagfile_information:\n  relative_file_paths:\n    - take_10.mcap\n    - 'take_2.mcap'\n  duration:\n    nanoseconds: 1\n": ["take_10.mcap", "take_2.mcap"],
        "rosbag2_bagfile_information:\n  relative_file_paths: []\n": [],
    }
    for i, (text, want) in enumerate(cases.items()):
        d = tmp_path / f"m{i}"
        d.mkdir()
        (d / "metadata.yaml").write_text(text)
        assert _metadata_order(str(d)) == want, text


@pytest.mark.parametrize("compression", ["zstd"])
def test_inline_metadata_list_orders_a_split_mcap_bag(raw, tmp_path, compression):
    pk = _packets(raw, size=3000)
    bag = tmp_path / "bag"
    bag.mkdir()
    names = ["take_10.mcap", "take_2.mcap"]
    half = len(pk) // 2 + 1
    for name, part in zip(names, (pk[:half], pk[half:])):
        openevent.stream.write_ros2_mcap(bag / name, "/cam/events", PACKET, part, compression=compression)
    (bag / "metadata.yaml").write_text("rosbag2_bagfile_information:\n  version: 5\n  storage_identifier: mcap\n"
                                       "  relative_file_paths: [take_10.mcap, take_2.mcap]\n  duration:\n    nanoseconds: 1\n")
    h = openevent.stream(str(bag), window_ms=50)
    a = _cat(list(h))
    assert [os.path.basename(f) for f in h.stats()["source"]["files"]] == names
    assert _same_events(a, _all(raw)) and int(np.count_nonzero(np.diff(a["t"]) < 0)) == 0
    assert h.stats()["source"]["late_events"] == 0


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts descriptors through /proc")
def test_mcap_close_releases_its_file_before_gc(raw, tmp_path):
    import gc
    bag = tmp_path / "ev.mcap"
    openevent.stream.write_ros2_mcap(bag, "/cam/events", PACKET, _packets(raw), compression="zstd")
    gc.disable()
    try:
        h = openevent.stream(str(bag), window_ms=50)
        next(h)
        assert _fds_to(bag) == 1
        h.close()
        assert _fds_to(bag) == 0
        st = h.stats()["source"]
        assert st["files"] == [str(bag)] and st["mcap_messages"] > 0
        assert list(h) == []
    finally:
        gc.enable()
    whole = list(openevent.stream(str(bag), window_ms=50))
    assert _fds_to(bag) == 0 and _same_events(_cat(whole), _all(raw))


def _split_bag(tmp_path, name, ev_path, names, listing):
    pk = _packets(ev_path, size=3000)
    bag = tmp_path / name
    bag.mkdir()
    half = len(pk) // 2 + 1
    for n, part in zip(names, (pk[:half], pk[half:])):
        openevent.stream.write_ros2_mcap(bag / n, "/cam/events", PACKET, part, compression="zstd")
    (bag / "metadata.yaml").write_text("rosbag2_bagfile_information:\n  version: 5\n  storage_identifier: mcap\n"
                                       f"  relative_file_paths:{listing}  duration:\n    nanoseconds: 1\n")
    return str(bag)


def test_inline_list_with_a_quoted_comma_keeps_every_event_in_order(tmp_path):
    src = tmp_path / "ev40k.raw"
    ue.write_raw(str(src), _synthetic(n=40_000, seed=11), format="evt3", geometry=(W, H))
    ref = _all(str(src))
    names = ["take,10.mcap", "take_2.mcap"]
    inline = _split_bag(tmp_path, "inline", str(src), names, ' ["take,10.mcap", take_2.mcap]\n')
    block = _split_bag(tmp_path, "block", str(src), names, '\n    - "take,10.mcap"\n    - take_2.mcap\n')
    got = {}
    for k, bag in (("inline", inline), ("block", block)):
        h = openevent.stream(bag, window_ms=50, rvt_voxels=True)
        ws = list(h)
        st = h.stats()["source"]
        assert [os.path.basename(f) for f in st["files"]] == names, k
        assert st["late_events"] == 0 and st["files_opened"] == 2, k
        a = _cat(ws)
        assert len(a) == len(ref) == 40_000 and _same_events(a, ref), k
        assert int(np.count_nonzero(np.diff(a["t"]) < 0)) == 0, k
        got[k] = ws
    assert [(w.t_start_us, w.t_end_us, w.n_events) for w in got["inline"]] == [(w.t_start_us, w.t_end_us, w.n_events) for w in got["block"]]
    assert all(np.array_equal(np.asarray(x.events), np.asarray(y.events)) and np.array_equal(x.rvt_voxels, y.rvt_voxels)
               for x, y in zip(got["inline"], got["block"]))


def test_rosbag2_file_lists_with_quotes_escapes_and_comments(tmp_path):
    from event_vision_sdk.stream import _metadata_order
    head = "rosbag2_bagfile_information:\n  version: 5\n  relative_file_paths:"
    tail = "  duration:\n    nanoseconds: 1\n"
    cases = [
        (' ["take,10.mcap", take_2.mcap]\n', ["take,10.mcap", "take_2.mcap"]),
        (" ['it''s,a.mcap', \"q\\\"x, y.mcap\", 'b #1.mcap']  # a, b\n", ["it's,a.mcap", 'q"x, y.mcap', "b #1.mcap"]),
        (' ["dir/a\\\\b.mcap",\n    \'c d.mcap\' ,\n    e.mcap ]\n', ["a\\b.mcap", "c d.mcap", "e.mcap"]),
        ("\n    - 'x, y.mcap'  # first\n    # comment line\n    - \"z#2.mcap\"\n    - plain,name.mcap # c\n",
         ["x, y.mcap", "z#2.mcap", "plain,name.mcap"]),
        (" [take_10.mcap, take_2.mcap]\n", ["take_10.mcap", "take_2.mcap"]),
        (" []\n", []),
    ]
    try:
        import yaml
    except ImportError:
        yaml = None
    for i, (listing, want) in enumerate(cases):
        d = tmp_path / f"q{i}"
        d.mkdir()
        text = head + listing + tail
        (d / "metadata.yaml").write_text(text)
        assert _metadata_order(str(d)) == want, text
        if yaml is not None:
            assert [os.path.basename(v) for v in yaml.safe_load(text)["rosbag2_bagfile_information"]["relative_file_paths"]] == want
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "metadata.yaml").write_text(head + ' ["take,10.mcap", take_2.mcap\n')
    with pytest.raises(ValueError, match="relative_file_paths"):
        _metadata_order(str(bad))


def test_capped_batch_calibrates_every_camera_geometry(tmp_path):
    small = tmp_path / "gen1_like_304x240.raw"
    big = tmp_path / "big_1280x720.raw"
    ev = _synthetic(n=60_000, seed=3)
    ev["x"] %= 304
    ev["y"] %= 240
    ue.write_raw(str(small), ev, format="evt3", geometry=(304, 240))
    ue.write_raw(str(big), _synthetic(n=60_000, seed=4), format="evt3", geometry=(W, H))
    for order in ((str(small), str(big)), (str(big), str(small))):
        want = {k: ((304, 240) if p == str(small) else (W, H)) for k, p in enumerate(order)}
        seen = []

        def det(cams, windows):
            assert len(cams) == 1
            for k, w in zip(cams, windows):
                seen.append((k, w.source_kind, w.width, w.height))
                if (w.width, w.height) != want[k]:
                    raise ValueError(f"camera {k} sent a {w.width}x{w.height} window; it is {want[k][0]}x{want[k][1]}")
            return _fake_detector(cams, windows)

        r = openevent.serve(openevent.serve.CallableBackend(det, max_batch=1), list(order), pace=4.0, window_ms=50, max_windows=6)
        s = r.summary
        assert {(k, w, h) for k, kind, w, h in seen if kind == "lut"} == {(0,) + want[0], (1,) + want[1]}
        assert all(c.get("error") is None and c["served"] > 0 for c in s["cameras"])
        assert {(k, w, h) for k, kind, w, h in seen if kind != "lut"} == {(0,) + want[0], (1,) + want[1]}
    t = {}

    def timed(cams, windows):
        time.sleep(0.004 if windows[0].width == W else 0.0)
        return _fake_detector(cams, windows)

    lut = openevent.serve.measure_lut(openevent.serve.CallableBackend(timed), 1, reps=3, warm=1, sensor_wh=[(304, 240), (W, H)])
    assert lut[1] >= 4.0


def test_box_outputs_reject_degenerate_arrays():
    from openevent.models._adapters import Detections
    def backend(o):
        return openevent.serve.CallableBackend(lambda cs, ws: [o for _ in ws], outputs="boxes")
    for o in (np.zeros((0, 6), np.float32), np.array(1.0), np.zeros((1, 5)), np.zeros((1, 6)), np.zeros((1, 8)), np.zeros(7),
              np.zeros((1, 2, 7))):
        with pytest.raises(ValueError, match=r"\(N, 7\) array") as e:
            backend(o).infer([0], [None])
        assert str(np.shape(o)) in str(e.value)
    for o, n in ((np.zeros((0, 7), np.float32), 0), (np.arange(14, dtype=np.float32).reshape(2, 7), 2), ([], 0)):
        got = backend(o).infer([0], [None])[0][0]
        assert got.shape == (n, 7) and got.dtype == np.float32
    d = Detections(np.array([[1, 2, 30, 40]], np.float32), np.array([0.8], np.float32), np.array([1]), ("car", "ped"), 50_000, 50_000, 50_000, 0.0)
    assert np.array_equal(backend(d).infer([0], [None])[0][0], np.array([[1, 2, 30, 40, 1, 0.8, 1]], np.float32))


def test_kinematics_frame_and_score_column():
    low = np.array([[10, 10, 40, 40, 1.0, 0.1, 0]], np.float32)
    assert _native.update_kinematics(low, None, 1, -1)[2] == 0
    gen1 = np.array([[280, 200, 300, 236, 1.0, 0.9, 0]], np.float32)
    assert not _native.update_kinematics(gen1, None, 1, -1, 304.0, 240.0)[3][7, 7]
    assert _native.update_kinematics(gen1, None, 1, -1)[3][7, 7]
    rs = _native.ServeScheduler(2, "bit-deficit", 50.0, width=304.0, height=240.0)
    assert rs.frame(0) == (304.0, 240.0)
    rs.set_frame(1, 1280.0, 720.0)
    assert rs.frame(1) == (1280.0, 720.0)
    with pytest.raises(ValueError):
        rs.set_frame(0, 0.0, 240.0)
