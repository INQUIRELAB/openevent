import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import receipt as R

REACH = Path(os.environ.get("EVENT_VISION_SDK_REACH_DIR") or "/nonexistent")
REACH_BASE = Path(os.environ.get("EVENT_VISION_SDK_REACH_BASELINE") or "/nonexistent")
KEY = REACH / "Com fundo" / "Key.aedat"
HEAD = b"#!AER-DAT2.0\r\n# AEChip: DVS128\r\n"
WORDS = [(1, 2, 1, 10), (5, 3, 0, 12), (2, 2, 1, 30), (127, 0, 0, 31), (0, 127, 1, 40)]
RAW_X, RAW_Y, RAW_P, RAW_T = [1, 5, 2, 127, 0], [2, 3, 2, 0, 127], [1, 0, 1, 0, 1], [10, 12, 30, 31, 40]
JAER_X, JAER_P = [126, 122, 125, 0, 127], [0, 1, 0, 1, 0]


def dvs128_file(path):
    path.write_bytes(HEAD + b"".join(struct.pack(">II", (y << 8) | (x << 1) | p, t) for x, y, p, t in WORDS))
    return str(path)


def cols(ev):
    return {k: np.asarray(getattr(ev, k)).copy() for k in "xypt"}


def test_dvs128_default_is_the_jaer_rule(tmp_path):
    ev = cols(ue.read(dvs128_file(tmp_path / "a.aedat")))
    assert ev["x"].tolist() == JAER_X and ev["p"].tolist() == JAER_P
    assert ev["y"].tolist() == RAW_Y and ev["t"].tolist() == RAW_T


def test_dvs128_jaer_named_equals_the_default(tmp_path):
    path = dvs128_file(tmp_path / "a.aedat")
    a, b = cols(ue.read(path)), cols(ue.read(path, convention="jaer"))
    assert all(np.array_equal(a[k], b[k]) for k in "xypt")


def test_dvs128_raw_returns_the_stored_values_the_old_reader_gave(tmp_path):
    ev = cols(ue.read(dvs128_file(tmp_path / "a.aedat"), convention="raw"))
    assert ev["x"].tolist() == RAW_X and ev["y"].tolist() == RAW_Y and ev["p"].tolist() == RAW_P and ev["t"].tolist() == RAW_T


def test_reach_profile_is_raw_and_reads_the_stored_values(tmp_path):
    assert ue.datasets.read_options("reach") == {"convention": "raw"}
    ev = cols(ue.read(dvs128_file(tmp_path / "a.aedat"), **ue.datasets.read_options("reach")))
    assert ev["x"].tolist() == RAW_X and ev["y"].tolist() == RAW_Y and ev["p"].tolist() == RAW_P and ev["t"].tolist() == RAW_T


def test_streaming_read_follows_the_convention(tmp_path):
    path = dvs128_file(tmp_path / "a.aedat")
    for kw, xs, ps in (({}, JAER_X, JAER_P), ({"convention": "raw"}, RAW_X, RAW_P)):
        got = cols(ue.open(path, **kw).read())
        assert got["x"].tolist() == xs and got["p"].tolist() == ps


def test_receipt_names_the_convention_and_reproduce_uses_it(tmp_path):
    path = dvs128_file(tmp_path / "a.aedat")
    for kw, name in (({}, "jaer"), ({"convention": "jaer"}, "jaer"), ({"convention": "raw"}, "raw")):
        rec = ue.open(path, **kw)
        img, r = ue.represent(rec.read(layout="soa"), "count_image", receipt="full", source=rec, offset=0)
        assert r["reader"]["convention"] == name
        assert R.loads(R.dumps(r))["reader"]["convention"] == name
        out = R.reproduce(r)
        assert out["ok"], out["failed"]
    other = dvs128_file(tmp_path / "b.aedat")
    rec = ue.open(other, convention="raw")
    img, r = ue.represent(rec.read(layout="soa"), "count_image", receipt="full", source=rec, offset=0)
    r2 = json.loads(json.dumps(r))
    r2["reader"]["convention"] = "jaer"
    assert not R.reproduce(r2)["ok"]


def test_receipt_of_a_davis_file_has_no_convention(tmp_path):
    g = np.random.default_rng(1)
    n = 50
    ev = ue.Events.from_arrays(g.integers(0, 346, n).astype(np.uint16), g.integers(0, 260, n).astype(np.uint16),
                               g.integers(0, 2, n).astype(np.uint8), np.arange(n, dtype=np.int64) + 10, geometry=(346, 260))
    path = tmp_path / "d.aedat"
    ue.write(str(path), ev, format="aedat2")
    rec = ue.open(str(path))
    img, r = ue.represent(rec.read(layout="soa"), "count_image", receipt=True, source=rec, offset=0)
    assert r["reader"]["convention"] is None


def test_convention_errors(tmp_path):
    path = dvs128_file(tmp_path / "a.aedat")
    with pytest.raises((ValueError, OSError)) as err:
        ue.read(path, convention="tonic")
    assert "convention" in str(err.value) and "jaer" in str(err.value) and "raw" in str(err.value)
    davis = tmp_path / "d.aedat"
    g = np.random.default_rng(2)
    ev = ue.Events.from_arrays(g.integers(0, 346, 20).astype(np.uint16), g.integers(0, 260, 20).astype(np.uint16),
                               g.integers(0, 2, 20).astype(np.uint8), np.arange(20, dtype=np.int64) + 10, geometry=(346, 260))
    ue.write(str(davis), ev, format="aedat2")
    for conv in ("jaer", "raw"):
        with pytest.raises((ValueError, OSError)) as err:
            ue.read(str(davis), convention=conv)
        assert "convention" in str(err.value) and "DVS128" in str(err.value)
    a3 = tmp_path / "e.aedat"
    a3.write_bytes(b"#!AER-DAT3.1\r\n#Format: RAW\r\n#Source 1: DVS128\r\n#!END-HEADER\r\n" + struct.pack("<HHIIIIII", 1, 1, 8, 4, 2, 2, 2, 2)
                   + struct.pack("<IIII", 1 | 2 << 17 | 3 << 2 | 2, 7, 1 | 4 << 17 | 5 << 2, 8))
    with pytest.raises((ValueError, OSError)) as err:
        ue.read(str(a3), convention="raw")
    assert "convention" in str(err.value) and "AEDAT2" in str(err.value)


def test_convention_is_refused_on_a_dataset_hdf5_layout(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("events")
        g["x"], g["y"] = np.array([1, 2, 3], dtype=np.uint16), np.array([1, 2, 3], dtype=np.uint16)
        g["t"], g["p"] = np.array([1, 2, 3], dtype=np.int64), np.array([0, 1, 1], dtype=np.uint8)
    assert len(ue.open(str(path), geometry=(304, 240)).read()) == 3
    for conv in ("jaer", "raw"):
        with pytest.raises((ValueError, OSError)) as err:
            ue.open(str(path), geometry=(304, 240), convention=conv).read()
        assert "convention" in str(err.value)


@pytest.mark.skipif(not KEY.exists(), reason=f"Reach file {KEY} is absent")
def test_reach_key_jaer_flips_x_and_polarity_on_every_event_and_never_y():
    raw = cols(ue.read(str(KEY), convention="raw"))
    jaer = cols(ue.read(str(KEY)))
    assert len(raw["t"]) == 2_175_721 and len(jaer["t"]) == 2_175_721
    assert np.all(jaer["x"] != raw["x"]) and np.all(jaer["p"] != raw["p"]) and not np.any(jaer["y"] != raw["y"])
    assert np.array_equal(jaer["x"].astype(np.int64), 127 - raw["x"].astype(np.int64))
    assert np.array_equal(jaer["p"].astype(np.int64), 1 - raw["p"].astype(np.int64))
    assert np.array_equal(jaer["t"], raw["t"])


@pytest.mark.skipif(not (REACH.exists() and REACH_BASE.exists()), reason="Reach files or the old-reader baseline are absent")
def test_reach_profile_output_equals_the_old_reader_on_every_reach_file():
    files = sorted(REACH.glob("*/*.aedat"))
    assert len(files) == 14
    for f in files:
        base = np.load(REACH_BASE / f"{f.parent.name.replace(' ', '_')}__{f.stem}.npz")
        got = cols(ue.read(str(f), **ue.datasets.read_options("reach")))
        for k in "xypt":
            assert got[k].dtype == base[k].dtype and np.array_equal(got[k], base[k]), (f.name, k)
