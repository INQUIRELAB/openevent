import json
import subprocess
import sys

import numpy as np
import pytest

import event_vision_sdk as ue

SPINNER = "data_extra/spinner.dat"
SPINNER_EVENTS = 54_165_303
TARGETS = {"dat": ("spinner.dat", {}), "hdf5": ("spinner.hdf5", {}), "hdf5_openeb": ("spinner_oeb.hdf5", {"layout": "openeb"})}

PEAK = r'''
import json, sys
import event_vision_sdk as ue
src, dst, kw = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
n = ue.write(dst, ue.open(src), **kw)
hwm = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM:"))
print(json.dumps({"bytes": n, "hwm_kib": hwm}))
'''


def _assert_same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert len(a) == len(b)
    for k in ("x", "y", "p", "t"):
        assert np.array_equal(a[k], b[k]), k


@pytest.fixture(scope="module")
def spinner(ref_dir):
    src = ref_dir / SPINNER
    if not src.exists():
        pytest.skip(f"{src} missing")
    ev = ue.read(str(src))
    assert len(ev) == SPINNER_EVENTS
    return src, ev


@pytest.mark.slow
@pytest.mark.parametrize("target", list(TARGETS))
def test_recording_streams_to_file(spinner, target, tmp_path):
    src, ev = spinner
    name, kw = TARGETS[target]
    dst = tmp_path / name
    run = subprocess.run([sys.executable, "-c", PEAK, str(src), str(dst), json.dumps(kw)], capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, run.stderr[-2000:]
    peak = json.loads(run.stdout)["hwm_kib"] * 1024
    assert peak < (16 * len(ev)) // 2, f"peak RSS {peak} bytes for {(16 * len(ev))} bytes of events"
    back = ue.read(str(dst))
    assert ue.open(str(dst)).geometry == ue.open(str(src)).geometry
    _assert_same(back, ev)


def test_event_stream_writes_windows(ref_dir, tmp_path):
    src = ref_dir / "data/80_balls.raw"
    if not src.exists():
        pytest.skip(f"{src} missing")
    dst = tmp_path / "balls.dat"
    ue.write(str(dst), ue.open(str(src)).stream(delta_t=10000))
    _assert_same(ue.read(str(dst)), ue.read(str(src)))


def test_raw_stream_is_refused(ref_dir, tmp_path):
    src = ref_dir / "data/80_balls.raw"
    if not src.exists():
        pytest.skip(f"{src} missing")
    dst = tmp_path / "balls.raw"
    with pytest.raises(Exception, match="cannot be written from a stream yet") as e:
        ue.write(str(dst), ue.open(str(src)), format="evt21")
    assert "write ue.read(source) instead" in str(e.value)
    assert not dst.exists()
