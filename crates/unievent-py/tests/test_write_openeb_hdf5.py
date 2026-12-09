import hashlib
import json
import os
import pathlib
import subprocess

import numpy as np
import pytest

import event_vision_sdk as ue

h5py = pytest.importorskip("h5py")

OPENEB_PYTHON = pathlib.Path(os.environ.get("EVENT_VISION_SDK_OPENEB_PYTHON") or "/nonexistent")
OPENEB_ROOT = pathlib.Path(os.environ.get("EVENT_VISION_SDK_OPENEB_ROOT") or "/nonexistent")
BASE_PYTHON = pathlib.Path(os.environ.get("EVENT_VISION_SDK_BASE_PYTHON") or "/nonexistent")

SOURCES = {"balls": "data/80_balls.raw", "sparklers": "data_extra/hdf5/sparklers.hdf5"}

OEB = r'''
import json, sys
import numpy as np
from metavision_core.event_io import EventsIterator
job = json.loads(sys.argv[1])
for src, dst in job["read"]:
    parts = [ev.copy() for ev in EventsIterator(src, delta_t=100000) if len(ev)]
    np.save(dst, np.concatenate(parts))
import metavision_sdk_stream as s
src, dst = job["write"]
it = EventsIterator(src, delta_t=100000)
h, w = it.get_size()
wr = s.HDF5EventFileWriter(dst)
wr.add_metadata("geometry", f"{w}x{h}")
for ev in it:
    if len(ev):
        wr.add_cd_events(ev)
wr.close()
'''

PLAIN = r'''
import sys
import event_vision_sdk as ue
ue.write(sys.argv[2], ue.read(sys.argv[1]), format="hdf5")
'''


def _openeb_env():
    lib = OPENEB_ROOT / "lib"
    return dict(os.environ, LD_LIBRARY_PATH=f"{lib}:{OPENEB_PYTHON.parent.parent / 'lib'}",
                MV_HAL_PLUGIN_PATH=str(lib / "metavision" / "hal" / "plugins"), HDF5_PLUGIN_PATH=str(lib / "hdf5" / "plugin"))


def _columns(a):
    a = np.asarray(a)
    return {k: np.asarray(a[k]).astype(np.int64) for k in ("x", "y", "p", "t")}


def _assert_same(a, b):
    a, b = _columns(a), _columns(b)
    assert len(a["t"]) == len(b["t"])
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def _layout(path):
    out = {}
    with h5py.File(path, "r") as f:
        out["/"] = ("group", None, sorted(f.attrs))
        f.visititems(lambda n, o: out.__setitem__(n, ("dataset", o.dtype.descr, sorted(o.attrs)) if isinstance(o, h5py.Dataset) else ("group", None, sorted(o.attrs))))
    return out


@pytest.fixture(scope="module")
def written(ref_dir, tmp_path_factory):
    if not OPENEB_PYTHON.exists() or not (OPENEB_ROOT / "lib").is_dir():
        pytest.skip("no OpenEB Python (set EVENT_VISION_SDK_OPENEB_PYTHON and EVENT_VISION_SDK_OPENEB_ROOT)")
    d = tmp_path_factory.mktemp("openeb_layout")
    out = {}
    for name, rel in SOURCES.items():
        src = ref_dir / rel
        if not src.exists():
            pytest.skip(f"{src} missing")
        ev = ue.read(str(src))
        dst = d / f"{name}.hdf5"
        ue.write(str(dst), ev, format="hdf5", layout="openeb")
        out[name] = (src, ev, dst, d / f"{name}_openeb.npy")
    ref = d / "balls_by_openeb.hdf5"
    job = {"read": [[str(v[2]), str(v[3])] for v in out.values()], "write": [str(out["balls"][0]), str(ref)]}
    run = subprocess.run([str(OPENEB_PYTHON), "-c", OEB, json.dumps(job)], capture_output=True, text=True, env=_openeb_env(), timeout=1800)
    if run.returncode:
        pytest.fail(f"OpenEB subprocess failed: {run.stderr[-2000:]}")
    return out, ref


@pytest.mark.parametrize("name", list(SOURCES))
def test_openeb_reads_every_event(written, name):
    _, ev, _, npy = written[0][name]
    got = np.load(npy)
    assert len(got) == len(ev) > 0
    _assert_same(got, ev)


@pytest.mark.parametrize("name", list(SOURCES))
def test_sdk_reads_its_openeb_layout_back(written, name):
    _, ev, dst, _ = written[0][name]
    _assert_same(ue.read(str(dst)), ev)


def test_indexes_equal_openeb_own_write(written):
    ours, ref = written[0]["balls"][2], written[1]
    with h5py.File(ours, "r") as a, h5py.File(ref, "r") as b:
        ia, ib = a["CD/indexes"], b["CD/indexes"]
        assert len(ia) == len(ib) > 0
        assert np.array_equal(ia["id"], ib["id"]) and np.array_equal(ia["ts"], ib["ts"])
        assert dict(ia.attrs) == dict(ib.attrs)
        assert dict(a.attrs) == dict(b.attrs)


def test_names_dtypes_and_attributes_equal_openeb(written):
    assert _layout(written[0]["balls"][2]) == _layout(written[1])


def test_plain_layout_is_byte_identical_to_base(ref_dir, tmp_path):
    if not BASE_PYTHON.exists():
        pytest.skip("no base-wheel Python (set EVENT_VISION_SDK_BASE_PYTHON)")
    src = ref_dir / SOURCES["balls"]
    base, ours = tmp_path / "base.hdf5", tmp_path / "ours.hdf5"
    run = subprocess.run([str(BASE_PYTHON), "-I", "-c", PLAIN, str(src), str(base)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    ue.write(str(ours), ue.read(str(src)), format="hdf5")
    digest = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (base, ours)]
    assert digest[0] == digest[1]


def test_layout_is_checked(tmp_path):
    ev = np.zeros(3, dtype=ue.EVENT_DTYPE)
    ev["t"] = [1, 2, 3]
    with pytest.raises(ValueError, match="HDF5 layout"):
        ue.write(str(tmp_path / "a.dat"), ev, geometry=(4, 4), layout="openeb")
    with pytest.raises(ValueError, match="unknown layout"):
        ue.write(str(tmp_path / "a.hdf5"), ev, geometry=(4, 4), layout="metavision")
