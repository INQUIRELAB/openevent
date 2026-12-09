import hashlib
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from event_vision_sdk import EVENT_DTYPE
from event_vision_sdk.openeb import EventsIterator

OPENEB_PYTHON = pathlib.Path(os.environ.get("EVENT_VISION_SDK_OPENEB_PYTHON") or "/nonexistent")
OPENEB_ROOT = pathlib.Path(os.environ.get("EVENT_VISION_SDK_OPENEB_ROOT") or "/nonexistent")

RECORDINGS = {
    "sparklers": ("data/sparklers.raw", "data_extra/hdf5/sparklers.hdf5", "out_extra/dat/sparklers_cd.dat"),
    "jets": ("data/200_jets_at_200hz.raw", "data_extra/hdf5/200_jets_at_200hz.hdf5", "out_extra/dat/200_jets_at_200hz_cd.dat"),
}
CONFIGS = {
    "dt": dict(mode="delta_t", delta_t=10000),
    "dt_seek": dict(mode="delta_t", delta_t=50000, start_ts=100000, max_duration=1000000),
    "dt_past_end": dict(mode="delta_t", delta_t=10000, start_ts=10000000000),
    "n": dict(mode="n_events", n_events=5000),
    "n_max": dict(mode="n_events", n_events=7777, max_duration=300000),
    "mixed": dict(mode="mixed", delta_t=10000, n_events=5000),
    "mixed_small": dict(mode="mixed", delta_t=10000, n_events=2000, max_duration=200000),
    "mixed_seek": dict(mode="mixed", delta_t=20000, n_events=3000, start_ts=40000, max_duration=500000),
}

HDF5_SEEK_PAST_END = "OpenEB HDF5 reader raises AssertionError when start_ts is past the last event"
MIXED_TRAILING_EMPTY = "OpenEB mixed mode keeps yielding empty windows past max_duration (assigns self.prev_ts, not prev_ts)"
RAW_MIXED_SEEK_SHORT = "OpenEB RAW reader in mixed mode gives a short first window after a seek; its own HDF5 and DAT readers do not"
HDF5_MIXED_GAP_ASSERT = "OpenEB HDF5 reader in mixed mode yields an empty window where events are, then raises AssertionError"
DAT_MIXED_DROPS_LAST = "OpenEB DAT reader in mixed mode drops the last partial window; its own RAW reader yields it"

DEFECTS = {
    ("sparklers", "hdf5", "dt_seek"): HDF5_SEEK_PAST_END,
    ("sparklers", "hdf5", "dt_past_end"): HDF5_SEEK_PAST_END,
    ("jets", "hdf5", "dt_past_end"): HDF5_SEEK_PAST_END,
    ("sparklers", "raw", "mixed_seek"): RAW_MIXED_SEEK_SHORT,
    ("jets", "hdf5", "mixed_seek"): MIXED_TRAILING_EMPTY,
    ("jets", "hdf5", "mixed"): HDF5_MIXED_GAP_ASSERT,
    ("jets", "dat", "mixed"): DAT_MIXED_DROPS_LAST,
}

KINDS = ("raw", "hdf5", "dat")

DUMP = r'''
import hashlib, json, sys
import numpy as np
from metavision_core.event_io import EventsIterator
jobs = json.loads(sys.argv[1])
out = []
for path, cfg in jobs:
    wins, err = [], None
    try:
        for ev in EventsIterator(path, **cfg):
            h = hashlib.sha1()
            for k in ("x", "y", "p", "t"):
                h.update(np.ascontiguousarray(ev[k]).astype(np.int64).tobytes())
            wins.append([int(ev.size), h.hexdigest()])
    except Exception as e:
        err = repr(e)
    out.append({"windows": wins, "err": err})
json.dump(out, sys.stdout)
'''


def _path(ref_dir, name, kind):
    return str(ref_dir / RECORDINGS[name][KINDS.index(kind)])


def _sdk(path, cfg):
    wins = []
    for ev in EventsIterator(path, **cfg):
        h = hashlib.sha1()
        for k in ("x", "y", "p", "t"):
            h.update(np.ascontiguousarray(ev[k]).astype(np.int64).tobytes())
        wins.append([int(ev.size), h.hexdigest()])
    return {"windows": wins, "err": None}


@pytest.fixture(scope="module")
def results(ref_dir):
    if not OPENEB_PYTHON.exists() or not (OPENEB_ROOT / "lib").is_dir():
        pytest.skip("no OpenEB Python (set EVENT_VISION_SDK_OPENEB_PYTHON and EVENT_VISION_SDK_OPENEB_ROOT)")
    keys = [(n, k, c) for n in RECORDINGS for k in KINDS for c in CONFIGS]
    jobs = [(_path(ref_dir, n, k), CONFIGS[c]) for n, k, c in keys]
    lib = OPENEB_ROOT / "lib"
    env = dict(os.environ, LD_LIBRARY_PATH=f"{lib}:{OPENEB_PYTHON.parent.parent / 'lib'}",
               MV_HAL_PLUGIN_PATH=str(lib / "metavision" / "hal" / "plugins"), HDF5_PLUGIN_PATH=str(lib / "hdf5" / "plugin"))
    run = subprocess.run([str(OPENEB_PYTHON), "-c", DUMP, json.dumps(jobs)], capture_output=True, text=True, env=env, timeout=900)
    if run.returncode:
        pytest.fail(f"OpenEB subprocess failed: {run.stderr[-2000:]}")
    openeb = dict(zip(keys, json.loads(run.stdout)))
    sdk = {key: _sdk(path, cfg) for key, (path, cfg) in zip(keys, jobs)}
    return openeb, sdk


def _first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", list(RECORDINGS))
def test_windows_match_openeb(results, name, kind, config):
    openeb, sdk = results
    key = (name, kind, config)
    o, s = openeb[key], sdk[key]["windows"]
    defect = DEFECTS.get(key)
    if defect is None:
        assert o["err"] is None, o["err"]
        i = _first_difference(o["windows"], s)
        assert o["windows"] == s, f"{len(o['windows'])} OpenEB windows, {len(s)} SDK windows, first difference at {i}"
        return
    if defect == HDF5_SEEK_PAST_END:
        assert o["err"].startswith("AssertionError") and "seek timestamp" in o["err"], defect
        assert sum(w[0] for w in s) == 0 and o["windows"] == []
    elif defect == MIXED_TRAILING_EMPTY:
        assert o["err"] is None
        assert o["windows"][:len(s)] == s and len(o["windows"]) > len(s)
        assert all(w[0] == 0 for w in o["windows"][len(s):]), defect
    elif defect == RAW_MIXED_SEEK_SHORT:
        assert o["err"] is None
        assert o["windows"][0][0] < CONFIGS[config]["n_events"] and o["windows"] != s, defect
        assert s == openeb[(name, "hdf5", config)]["windows"] == openeb[(name, "dat", config)]["windows"]
    elif defect == HDF5_MIXED_GAP_ASSERT:
        assert o["err"].startswith("AssertionError"), defect
        n = len(o["windows"]) - 1
        assert s[:n] == o["windows"][:n] and o["windows"][n][0] == 0 < s[n][0], defect
        assert s == openeb[(name, "raw", config)]["windows"]
    elif defect == DAT_MIXED_DROPS_LAST:
        assert o["err"] is None
        assert o["windows"] == s[:-1], defect
        assert s == openeb[(name, "raw", config)]["windows"]


def test_every_named_defect_is_seen(results):
    openeb, sdk = results
    seen = {d for key, d in DEFECTS.items() if openeb[key]["windows"] != sdk[key]["windows"] or openeb[key]["err"]}
    assert seen == set(DEFECTS.values())


@pytest.mark.parametrize("cfg", [
    dict(mode="delta_t", delta_t=1000000),
    dict(mode="delta_t", delta_t=1000000, copy=False),
    dict(mode="n_events", n_events=100003),
    dict(mode="n_events", n_events=100003, max_duration=2000000, relative_timestamps=True),
    dict(mode="mixed", delta_t=1000000, n_events=70000),
])
def test_windows_keep_the_eventcd_layout(ref_dir, cfg):
    wins = list(EventsIterator(_path(ref_dir, "sparklers", "raw"), **cfg))
    assert any(len(w) > 1 << 16 for w in wins)
    assert all(w.dtype == EVENT_DTYPE and w.dtype.itemsize == 16 for w in wins)
    if cfg.get("copy", True):
        assert all(w.flags.writeable for w in wins)
