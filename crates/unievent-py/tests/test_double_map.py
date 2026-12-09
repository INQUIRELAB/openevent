import os
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="double-mapped buffers are Linux only")

CHILD = """
import sys
import numpy as np
import event_vision_sdk as ue
whole = np.asarray(ue.read(sys.argv[1]))
chunks = [np.asarray(c) for c in ue.open(sys.argv[1]).stream()]
pairs = sum("event-vision-sdk-events" in line for line in open("/proc/self/maps"))
print(len(whole), sum(len(c) for c in chunks), pairs)
"""


def run(path, value):
    env = {k: v for k, v in os.environ.items() if k != "EVENT_VISION_SDK_DOUBLE_MAP"}
    if value is not None:
        env["EVENT_VISION_SDK_DOUBLE_MAP"] = value
    child = subprocess.run([sys.executable, "-c", CHILD, str(path)], capture_output=True, text=True, timeout=60, env=env)
    assert child.returncode == 0, child.stderr[-1500:]
    return [int(v) for v in child.stdout.split()]


@pytest.mark.parametrize("value", [None, "1", "yes"])
def test_pairs_are_on_unless_opted_out(raw_files, value):
    whole, chunks, pairs = run(raw_files["evt3"], value)
    assert (whole, chunks) == (300_000, 300_000) and pairs > 0, f"PAIRS_ARE_ON_BY_DEFAULT {value} {pairs}"


def test_the_opt_out_makes_no_pair(raw_files):
    whole, chunks, pairs = run(raw_files["evt3"], "0")
    assert (whole, chunks, pairs) == (300_000, 300_000, 0), f"THE_OPT_OUT_MUST_MAKE_NO_PAIR {pairs}"
