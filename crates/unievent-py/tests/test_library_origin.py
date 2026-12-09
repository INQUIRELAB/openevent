"""On Windows, a runtime C library named by absolute path loads its dependencies from its own directory."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROBE = r"""
import ctypes, json, os, sys
from ctypes import wintypes
import event_vision_sdk as ue
k32 = ctypes.WinDLL('kernel32', use_last_error=True)
k32.GetModuleHandleW.restype = wintypes.HMODULE
k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
k32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
def loaded():
    found = {}
    for name in os.listdir(sys.argv[2]):
        handle = k32.GetModuleHandleW(name)
        if handle:
            buf = ctypes.create_unicode_buffer(32768)
            k32.GetModuleFileNameW(handle, buf, len(buf))
            found[name] = buf.value
    return found
before = loaded()
ue.open(sys.argv[1]).read()
print(json.dumps({'before': before, 'after': loaded()}))
"""


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows dependency search order')
def test_absolute_library_path_loads_dependencies_from_its_directory(tmp_path):
    h5py = pytest.importorskip('h5py')
    source = Path(os.environ.get('EVENT_VISION_SDK_HDF5_LIBRARY') or Path(h5py.__file__).parent / 'hdf5.dll')
    if not source.is_absolute() or not source.exists():
        pytest.skip('no libhdf5 file (set EVENT_VISION_SDK_HDF5_LIBRARY to its absolute path)')
    lib = tmp_path / 'lib'
    lib.mkdir()
    for dll in source.parent.glob('*.dll'):
        shutil.copy2(dll, lib)
    data = tmp_path / 'dsec.h5'
    with h5py.File(data, 'w') as f:
        for key, values in dict(x=[2, 4], y=[3, 5], t=[7, 8], p=[1, 0]).items():
            f['events/' + key] = np.array(values, dtype='i8')
        f['t_offset'] = 100
        f['ms_to_idx'] = [0]
    env = {**os.environ, 'EVENT_VISION_SDK_HDF5_LIBRARY': str(lib / source.name)}
    run = subprocess.run([sys.executable, '-c', PROBE, str(data), str(lib)], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    seen = json.loads(run.stdout)
    assert seen['before'] == {}, f'loaded before the read: {seen["before"]}'
    loaded = seen['after']
    assert source.name.lower() in {name.lower() for name in loaded}, f'{source.name} was not loaded from {lib}'
    dependencies = sorted(name for name in loaded if name.lower() != source.name.lower())
    assert dependencies, f'no dependency of {source.name} was loaded from {sorted(os.listdir(lib))}'
    paths = {name: str(Path(path).resolve()).lower() for name, path in loaded.items()}
    assert paths == {name: str((lib / name).resolve()).lower() for name in loaded}
