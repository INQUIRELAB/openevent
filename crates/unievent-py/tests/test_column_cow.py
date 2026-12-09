import os
import subprocess
import sys

import pytest

pytest.importorskip("torch", exc_type=ImportError)

CHILD = r"""
import ctypes, sys, warnings
import numpy as np
import torch
import event_vision_sdk as ue

warnings.simplefilter("ignore")
ev = ue.open(sys.argv[1]).read(layout="soa")


def chain(a):
    while a is not None:
        yield type(a).__name__
        a = getattr(a, "base", None)


assert "_Mapped" in list(chain(ev.x)), list(chain(ev.x))
before = [np.array(getattr(ev, k)) for k in "xypt"]
xt = torch.from_numpy(ev.x).view(torch.int16)
xt.add_(7)
t = np.asarray(ev.t)
ctypes.memset(t.ctypes.data, 0x5A, t.nbytes)
assert int(xt[0]) == int(before[0][0]) + 7 and int(xt[-1]) == int(before[0][-1]) + 7
assert (t == np.frombuffer(b"\x5a" * 8, np.int64)[0]).all()
for k, b in zip("xypt", before):
    assert np.array_equal(getattr(ev, k), b), k
alive = ev.x
taken = ev.take()
for k, b in zip("xypt", before):
    assert taken[k].flags.writeable and np.array_equal(taken[k], b), k
taken["t"][:] = 0
taken["x"][:] = 0
assert not taken["t"].any() and not taken["x"].any()
assert np.array_equal(alive, before[0]) and int(xt[0]) == int(before[0][0]) + 7
del xt, t
print("COW_OK", len(b))
"""


@pytest.mark.parametrize("name", ["pedestrians.raw", "laser.raw"])
def test_writes_through_numpy_and_torch_never_reach_storage(ref_dir, name):
    f = ref_dir / "data" / name
    if not f.exists():
        pytest.skip(f"no {name}")
    env = dict(os.environ, EVENT_VISION_SDK_SEAL="0")
    r = subprocess.run([sys.executable, "-c", CHILD, str(f)], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "COW_OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
