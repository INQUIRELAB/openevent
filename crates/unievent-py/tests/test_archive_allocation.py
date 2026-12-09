"""Archive argument validation and fallible packet allocation in a bounded child."""
import json
import os
import subprocess
import sys
import pytest


@pytest.mark.parametrize("packet_bytes,expected", [((1 << 32) + 64, "ValueError"), ((1 << 32) - 4097, "MemoryError")])
@pytest.mark.skipif(sys.platform == "win32", reason="needs the POSIX resource module")
@pytest.mark.skipif(sys.platform == "darwin", reason="macOS has no /proc/self/statm and refuses to set RLIMIT_AS")
def test_today_archive_packet_allocation(tmp_path, packet_bytes, expected):
    script = r'''
import json, os, resource, sys
import numpy as np
import event_vision_sdk as ue
events = ue.Events.from_arrays([1], [1], [1], [1], (8, 8))
vms = int(open('/proc/self/statm').read().split()[0]) * os.sysconf('SC_PAGE_SIZE')
resource.setrlimit(resource.RLIMIT_AS, (vms + (64 << 20), resource.getrlimit(resource.RLIMIT_AS)[1]))
try:
    ue.archive.write(sys.argv[1], events, packet_bytes=int(sys.argv[2]))
except BaseException as error:
    print(json.dumps({'type': type(error).__name__}), flush=True)
'''
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path / "output.mcap"), str(packet_bytes)], capture_output=True, text=True, timeout=30)
    result_type = None
    if result.returncode == 0 and result.stdout.strip():
        result_type = json.loads(result.stdout.strip())["type"]
    assert result.returncode == 0 and result_type == expected, "ARCHIVE_PACKET_MUST_RAISE_PYTHON_ERROR: " + repr((result.returncode, result.stdout, result.stderr))
