import pytest
import os
import subprocess
import sys
import textwrap


@pytest.mark.skipif(sys.platform == "win32", reason="needs the POSIX resource module")
@pytest.mark.skipif(sys.platform == "darwin", reason="macOS refuses to set RLIMIT_AS, so the address-space limit cannot be applied")
def test_represent_on_huge_declared_geometry_raises_instead_of_aborting():
    code = textwrap.dedent("""
        import resource
        import numpy as np
        import event_vision_sdk as ue
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
        ev = {"x": np.zeros(1, np.uint16), "y": np.zeros(1, np.uint16), "p": np.ones(1, np.uint8), "t": np.zeros(1, np.int64)}
        try:
            ue.represent(ev, "event_count", geometry=(65535, 65535))
        except (MemoryError, ValueError) as e:
            print("raised", type(e).__name__)
    """)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env)
    assert p.returncode == 0 and "raised" in p.stdout, (p.returncode, p.stderr[-400:])
