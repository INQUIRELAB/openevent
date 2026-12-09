import json
import os
import subprocess
import sys
import textwrap

import pytest

CODE = """
import json, resource, sys
import numpy as np
import event_vision_sdk as ue
a, b, layout = sys.argv[1], sys.argv[2], sys.argv[3]
col = (lambda e: np.asarray(e.t)) if layout == "soa" else (lambda e: e["t"])
flt = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_minflt
first = ue.read(a, layout=layout)
held = col(first)
want = np.array(held, copy=True)
del first
other = ue.read(b, layout=layout)
again = ue.read(a, layout=layout)
same_again = bool(np.array_equal(col(again), want))
del other, again
f0 = flt(); r = ue.read(a, layout=layout); col(r); f1 = flt(); del r
f2 = flt(); r = ue.read(a, layout=layout); col(r); f3 = flt()
taken = r.take() if layout == "soa" else None
if taken is not None:
    t = taken["t"] if isinstance(taken, dict) else taken.t
    t[:100] = -7
    del t, taken
del r
fresh = ue.read(a, layout=layout)
print(json.dumps(dict(held=bool(np.array_equal(held, want)), again=same_again, fresh=bool(np.array_equal(col(fresh), want)), faults=[f1 - f0, f3 - f2], n=int(len(want)))))
"""


def run(a, b, layout):
    env = {k: v for k, v in os.environ.items() if k != "EVENT_VISION_SDK_SEAL"}
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(CODE), str(a), str(b), layout], capture_output=True, text=True, timeout=300, env=env)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(sys.platform != "linux", reason="whole-read storage reuse is Linux-only")
@pytest.mark.parametrize("layout", ["soa", "aos"])
def test_whole_reads_reuse_storage_without_touching_held_arrays(raw_files, layout):
    got = run(raw_files["evt3"], raw_files["evt21"], layout)
    assert got["held"] and got["again"] and got["fresh"], "A_REUSED_WHOLE_READ_MUST_NOT_CHANGE_HELD_OR_LATER_EVENTS " + json.dumps(got)
    assert got["n"] == 300_000
    assert got["faults"][1] * 4 < max(got["n"] * 13 // 4096, 1), "A_REPEATED_WHOLE_READ_MUST_REUSE_ITS_STORAGE " + json.dumps(got)
