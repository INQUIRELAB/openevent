"""Regression checks through the installed wheel's public API."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import event_vision_sdk as ue

from conftest import synth_events


def test_today_cargo_drives_python_version():
    crate = Path(__file__).resolve().parents[1]
    text = (crate / 'pyproject.toml').read_text()
    assert 'dynamic = ["version"]' in text, 'Python version is still hand maintained'
    assert '\nversion = ' not in text
    from importlib.metadata import version
    assert version('event_vision_sdk') == ue.__version__.replace('-alpha.', 'a').replace('-beta.', 'b').replace('-rc.', 'rc')

def test_today_import_under_memory_limit():
    if sys.platform == 'win32':
        pytest.skip('RLIMIT_AS is POSIX only')
    if sys.platform == 'darwin':
        pytest.skip('macOS refuses to set RLIMIT_AS, so the address-space limit cannot be applied')
    # No NumPy imported in the child; test the package's first import. A caller's
    # large BLAS default must not turn a Rust panic into a failed import.
    env = os.environ.copy()
    env['OPENBLAS_NUM_THREADS'] = '128'
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env.pop(key, None)
    code = 'import resource; resource.setrlimit(resource.RLIMIT_AS, (4000000*1024, 4000000*1024)); import event_vision_sdk; print(event_vision_sdk.__version__)'
    result = subprocess.run([sys.executable, '-c', code], env=env, text=True, capture_output=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
