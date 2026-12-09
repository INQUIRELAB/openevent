import glob
import os

import numpy as np

from ._native import GpuRecording
from .input import Input


def _packed_kind(path):
    if not path.endswith((".dat", ".raw")):
        return None, 0
    with open(path, "rb") as f:
        head = f.read(4096)
        pos = 0
        lines = []
        while True:
            while pos < len(head) and head[pos:pos + 1] == b"%":
                e = head.find(b"\n", pos)
                if e < 0:
                    if len(head) < (1 << 16):
                        more = f.read((1 << 16) - len(head))
                        if more:
                            head += more
                            continue
                    return None, 0
                lines.append(head[pos:e])
                pos = e + 1
            if pos >= len(head) and len(head) < (1 << 16):
                more = f.read((1 << 16) - len(head))
                if more:
                    head += more
                    continue
            break
    text = b"\n".join(lines).lower()
    if path.endswith(".dat"):
        if pos + 2 > len(head) or head[pos + 1] != 8 or head[pos] not in (0x00, 0x0C):
            return None, 0
        return "dat", pos + 2
    if b"evt3" in text or b"evt 3.0" in text:
        return "evt3", pos
    return None, 0


def _nvrtc():
    try:
        import nvidia.cuda_nvrtc as m
    except ImportError:
        return []
    out = []
    for root in m.__path__:
        out += sorted(glob.glob(os.path.join(root, "lib", "libnvrtc.so*"))) + sorted(glob.glob(os.path.join(root, "bin", "nvrtc64_*.dll")))
    return out


def open_gpu(path, *, window_us=50_000, bins=10, cutoff=10, downsample=1, closed=False, device=0, geometry=None):
    path = os.fspath(path)
    kind, at = _packed_kind(path)
    if kind is None:
        raise ValueError(f"{path}: the GPU reader takes EVT 3.0 .raw and Prophesee .dat files")
    if geometry is None:
        from . import open as _open
        geometry = _open(path).geometry
    w, h = (int(v) for v in geometry)
    ow, oh = Input(window_us=window_us, downsample=downsample).output((w, h))
    body = np.fromfile(path, dtype=np.uint8, offset=at)
    rec, why = GpuRecording.open(device, _nvrtc(), body, kind, h, w, oh, ow, downsample, bins, cutoff, closed, window_us)
    if rec is None:
        raise RuntimeError(f"{path}: the GPU reader cannot take this file: {why}")
    return rec
