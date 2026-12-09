import os
import subprocess
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
hdf5plugin = pytest.importorskip("hdf5plugin")

import event_vision_sdk as ue
from event_vision_sdk import _native as n

if not os.environ.get("EVENT_VISION_SDK_HDF5_LIBRARY"):
    pytest.skip("no libhdf5 file (set EVENT_VISION_SDK_HDF5_LIBRARY to its absolute path)", allow_module_level=True)

N = 300_000
CHUNK = 39043


def columns():
    rng = np.random.default_rng(7)
    return {
        "x": rng.integers(0, 304, N).astype(np.uint16),
        "y": rng.integers(0, 240, N).astype(np.uint16),
        "p": rng.integers(0, 2, N).astype(np.uint8),
        "t": np.cumsum(rng.integers(0, 3, N)).astype(np.int64),
    }


def write(path, cname):
    data = columns()
    with h5py.File(path, "w") as f:
        for k, v in data.items():
            f.create_dataset(f"events/{k}", data=v, chunks=(CHUNK,), **hdf5plugin.Blosc(cname=cname, clevel=1, shuffle=hdf5plugin.Blosc.BITSHUFFLE))
        f["events/width"] = 304
        f["events/height"] = 240
    return data


def child(body, path, plugin):
    env = {k: v for k, v in os.environ.items() if k != "HDF5_PLUGIN_PATH"}
    if plugin:
        env["HDF5_PLUGIN_PATH"] = hdf5plugin.PLUGIN_PATH
    return subprocess.run([sys.executable, "-c", body, str(path)], env=env, capture_output=True, text=True, timeout=120)


READ = """
import sys, numpy as np, event_vision_sdk as ue
r = ue.open(sys.argv[1]).read(layout="soa")
np.savez(sys.argv[1] + ".npz", x=r.x, y=r.y, p=r.p, t=r.t)
print("read")
"""


def same(path, data):
    got = np.load(str(path) + ".npz")
    for k, v in data.items():
        assert np.array_equal(got[k], v), k


@pytest.mark.parametrize("plugin", [False, True])
def test_zstd_bitshuffle_with_short_trailing_blocks_equals_the_written_values(tmp_path, plugin):
    path = tmp_path / "zstd.h5"
    data = write(path, "zstd")
    r = child(READ, path, plugin)
    assert r.returncode == 0, r.stderr[-800:]
    same(path, data)


def test_zstd_file_reads_selectively_without_a_plugin_path(tmp_path):
    path = tmp_path / "zstd.h5"
    write(path, "zstd")
    body = """
import sys, numpy as np, event_vision_sdk as ue
from event_vision_sdk import _native as n
ends = np.array([50_000, 200_000], np.int64)
rd = n.WindowReader(ue.open(sys.argv[1]), "rvt_2024", select=True, ends=ends, dt_us=1000, bins=10)
assert rd.selective
print("selective")
"""
    r = child(body, path, False)
    assert r.returncode == 0 and "selective" in r.stdout, r.stderr[-800:]


def test_plugin_path_set_after_h5py_import_still_finds_the_plugin(tmp_path):
    path = tmp_path / "lz4.h5"
    data = write(path, "lz4")
    body = """
import os, sys, h5py, hdf5plugin
os.environ["HDF5_PLUGIN_PATH"] = hdf5plugin.PLUGIN_PATH
import numpy as np, event_vision_sdk as ue
from event_vision_sdk import _native as n
ends = np.array([50_000], np.int64)
rd = n.WindowReader(ue.open(sys.argv[1]), "rvt_2024", select=True, ends=ends, dt_us=1000, bins=10)
assert rd.selective
r = ue.open(sys.argv[1]).read(layout="soa")
np.savez(sys.argv[1] + ".npz", x=r.x, y=r.y, p=r.p, t=r.t)
"""
    r = child(body, path, False)
    assert r.returncode == 0, r.stderr[-800:]
    same(path, data)


def test_codec_with_no_native_decoder_and_no_plugin_fails_loudly(tmp_path):
    path = tmp_path / "lz4.h5"
    write(path, "lz4")
    r = child(READ, path, False)
    assert r.returncode != 0
    assert "ReadError" in r.stderr and "plugin" in r.stderr


def test_codec_with_no_native_decoder_uses_the_plugin_when_it_is_there(tmp_path):
    path = tmp_path / "lz4.h5"
    data = write(path, "lz4")
    r = child(READ, path, True)
    assert r.returncode == 0, r.stderr[-800:]
    same(path, data)


@pytest.mark.parametrize("name, ok", [
    ("moorea_2019-06-21_001_427500000_487500000_td.h5", True),
    ("moorea_2019-01-30_000_td_671500000_731500000_td.h5", True),
    ("moorea_2019-06-21_001_427500000_487500000_td.dat.h5", False),
    ("17-03-30_12-53-58_1037500000_1097500000_td.h5", False),
    ("recording_td.h5", False),
])
def test_1mpx_recording_name_gives_the_geometry(tmp_path, name, ok):
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f["events/x"] = np.array([1, 1279], np.uint16)
        f["events/y"] = np.array([2, 719], np.uint16)
        f["events/p"] = np.array([0, 1], np.uint8)
        f["events/t"] = np.array([0, 1], np.int64)
    if ok:
        assert ue.open(str(path)).read(layout="soa").geometry == (1280, 720)
    else:
        with pytest.raises(ue.ReadError, match="geometry"):
            ue.open(str(path)).read(layout="soa")
    assert ue.open(str(path), geometry=(1300, 800)).read(layout="soa").geometry == (1300, 800)


WINDOWS = """
import sys, numpy as np, event_vision_sdk as ue
from event_vision_sdk import _native as n
ends = np.array([int(v) for v in sys.argv[2].split(",")], np.int64)
def run(path, select):
    rd = n.WindowReader(ue.open(path), "rvt_2024", select=select, ends=ends, dt_us=1000, bins=10)
    out = np.empty((len(ends) + 1,) + tuple(rd.shape), np.uint8)
    got = 0
    while k := rd.fill(out[got:]):
        got += k
    return rd, out[:got]
"""

COMPARE = """
rd, a = run(sys.argv[1], True)
assert rd.selective
_, b = run(sys.argv[3], False)
assert len(a) == len(ends) and np.array_equal(a, b), (len(a), int((a != b).sum()))
print("skipped", rd.skipped)
"""


def compare(path, ends, full):
    env = {k: v for k, v in os.environ.items() if k != "HDF5_PLUGIN_PATH"}
    argv = [sys.executable, "-c", WINDOWS + COMPARE, str(path), ",".join(str(int(e)) for e in ends), str(full)]
    r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    return int(r.stdout.split()[1])


def write_columns(path, data):
    with h5py.File(path, "w") as f:
        for k, v in data.items():
            f.create_dataset(f"events/{k}", data=v, chunks=(CHUNK,), **hdf5plugin.Blosc(cname="zstd", clevel=1, shuffle=hdf5plugin.Blosc.BITSHUFFLE))
        f["events/width"] = 304
        f["events/height"] = 240


def spoil(path, column, chunk):
    with h5py.File(path, "r") as f:
        info = f[f"events/{column}"].id.get_chunk_info_by_coord((chunk * CHUNK,))
    with open(path, "r+b") as f:
        f.seek(info.byte_offset)
        f.write(b"\xff" * info.size)


def test_setup_reads_no_time_chunk_it_does_not_need(tmp_path):
    clean = tmp_path / "clean.h5"
    t = write(clean, "zstd")["t"]
    path = tmp_path / "spoiled.h5"
    path.write_bytes(clean.read_bytes())
    spoil(path, "t", 1)
    spoil(path, "x", 2)
    assert compare(path, t[[250_000, 258_000]], clean) > N // 2


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_located_blocks_give_the_windows_of_a_full_read(tmp_path, seed):
    path = tmp_path / "zstd.h5"
    t = write(path, "zstd")["t"]
    compare(path, np.sort(np.random.default_rng(seed).integers(t[0] - 5_000, t[-1] + 5_000, 40)), path)


def test_times_out_of_order_fall_back_to_the_full_index(tmp_path):
    path = tmp_path / "zstd.h5"
    data = columns()
    data["t"] = data["t"][::-1].copy()
    write_columns(path, data)
    compare(path, [data["t"][0] + 10, data["t"][0] + 2_000], path)


def test_events_outside_the_frame_do_not_derail_a_selected_run(tmp_path):
    path = tmp_path / "zstd.h5"
    data = columns()
    data["x"][255_000:255_010] = 400
    write_columns(path, data)
    compare(path, data["t"][[250_000, 258_000]], path)


def test_a_late_event_in_the_block_before_a_window_is_kept(tmp_path):
    path = tmp_path / "zstd.h5"
    data = columns()
    k = 3 * CHUNK
    t = data["t"]
    t[k - 1] = t[k] + 3_000
    write_columns(path, data)
    compare(path, [t[k] + 3_500], path)
