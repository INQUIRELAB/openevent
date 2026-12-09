import json

import numpy as np
import pytest

import event_vision_sdk as ue

W = 1000
T0 = 7000


def events(n=50):
    ev = np.zeros(n, dtype=ue.EVENT_DTYPE)
    i = np.arange(n)
    ev["x"], ev["y"], ev["p"], ev["t"] = i * 7 % 64, i * 5 % 48, i % 2, T0 + i * 97
    return ev


def write(path, ev):
    ue.write_raw(str(path), ev, format="evt3", geometry=(64, 48))
    return str(path)


def verdicts(c):
    return [v["verdict"] for v in c]


def test_intact_file_is_exact_in_every_window(tmp_path):
    path = write(tmp_path / "a.raw", events())
    sidecar = ue.cert.seal(path, window_us=W)
    assert sidecar == path + ".ueseal"
    s = json.load(open(sidecar))
    assert (s["schema"], s["version"], s["window_us"], s["t0"], len(s["windows"])) == ("event_vision_sdk.seal", 3, W, T0, 5)
    assert sum(w[0] for w in s["windows"]) == 50
    c = ue.cert.certify(path, seal=sidecar)
    assert verdicts(c) == ["exact"] * 5
    assert c.file_identical is True and len(c.kept()) == 5


def test_one_moved_event_changes_only_its_window(tmp_path):
    ev = events()
    sidecar = ue.cert.seal(write(tmp_path / "a.raw", ev), window_us=W, out=tmp_path / "a.seal")
    ev["x"][23] = (ev["x"][23] + 1) % 64
    c = ue.cert.certify(write(tmp_path / "b.raw", ev), seal=sidecar)
    k = (int(ev["t"][23]) - T0) // W
    assert [i for i, v in enumerate(verdicts(c)) if v != "exact"] == [k]
    assert c.file_identical is False


def test_leading_cut_changes_the_windows_before_it(tmp_path):
    ev = events()
    path = write(tmp_path / "a.raw", ev)
    s = json.load(open(ue.cert.seal(path, window_us=W)))
    cut = write(tmp_path / "b.raw", ev[ev["t"] >= T0 + 2 * W])
    c = ue.cert.certify(cut, seal=s)
    assert verdicts(c) == ["changed", "changed", "exact", "exact", "exact"]
    assert c[0]["count"] == 0 and c[0]["sealed_count"] > 0
    led = ue.cert.certify(cut, window_us=W)
    assert led.mode == "ledger" and led.state == "unproven"
    assert verdicts(led) == ["kept"] * 3
    assert led.verdict_at(T0) == "unknown" and led.verdict_at(T0 + 2 * W) == "kept"


def flip_first_time_high(src, out):
    b = open(src, "rb").read()
    at = 0
    while b[at:at + 1] == b"%":
        at = b.index(b"\n", at) + 1
    w = int.from_bytes(b[at:at + 4], "little")
    assert w >> 28 == 0x8
    open(out, "wb").write(b[:at] + (w ^ 1).to_bytes(4, "little") + b[at + 4:])
    return str(out)


def test_declared_geometry_edit_changes_every_window(tmp_path):
    ev = events()
    sidecar = ue.cert.seal(write(tmp_path / "a.raw", ev), window_us=W)
    b = str(tmp_path / "b.raw")
    ue.write_raw(b, ev, format="evt3", geometry=(128, 96))
    c = ue.cert.certify(b, seal=sidecar)
    assert verdicts(c) == ["changed"] * 5 and c.kept() == []
    assert c.metadata_changed == ["geometry 64x48 -> 128x96"]


def test_first_time_high_flip_changes_every_window_for_the_default_base(tmp_path):
    ev = events()
    a = str(tmp_path / "a.raw")
    ue.write_raw(a, ev, format="evt2", geometry=(64, 48))
    sidecar = ue.cert.seal(a, window_us=W)
    b = flip_first_time_high(a, tmp_path / "b.raw")
    assert np.array_equal(np.asarray(ue.read(a, time_base="absolute").t), np.asarray(ue.read(b, time_base="absolute").t))
    assert not np.array_equal(np.asarray(ue.read(a).t), np.asarray(ue.read(b).t))
    c = ue.cert.certify(b, seal=sidecar)
    assert verdicts(c) == ["changed"] * 5
    assert c.time_base == "first"
    c = ue.cert.certify(b, seal=sidecar, time_base="absolute")
    assert verdicts(c) == ["exact"] * 5 and c.time_base == "absolute"


def test_window_mismatch_and_foreign_json_are_refused(tmp_path):
    path = write(tmp_path / "a.raw", events())
    sidecar = ue.cert.seal(path, window_us=W)
    with pytest.raises(ValueError):
        ue.cert.certify(path, seal=sidecar, window_us=2 * W)
    with pytest.raises(ValueError):
        ue.cert.certify(path, seal={"schema": "other"})
