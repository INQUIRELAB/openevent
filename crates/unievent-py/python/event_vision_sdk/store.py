import builtins
import os
import numpy as np
from . import _native

DTYPE = np.dtype(_native.EVENT_DTYPE)
KERNEL = os.path.join(os.path.dirname(__file__), "store_decode.cu")


def _records(events):
    a = np.ascontiguousarray(np.asarray(events))
    if a.dtype != DTYPE:
        r = np.zeros(len(a), dtype=DTYPE)
        for k in ("x", "y", "p", "t"):
            r[k] = a[k]
        a = r
    return a.view(np.uint8)


def write(path, events, width, height):
    return _native.store_write(os.fspath(path), _records(events), int(width), int(height))


def encode(events, width, height):
    return _native.store_encode(_records(events), int(width), int(height))


def decode(data):
    return _native.store_decode(np.frombuffer(data, dtype=np.uint8)).view(DTYPE)


class Store:
    def __init__(self, path):
        self._r = _native.StoreReader(os.fspath(path))

    def read(self):
        return self._r.read().view(DTYPE)

    def window(self, t0, t1):
        return self._r.window(int(t0), int(t1)).view(DTYPE)

    def __len__(self):
        return self._r.events

    @property
    def sensor_size(self):
        return (self._r.width, self._r.height)

    @property
    def time_span(self):
        return (self._r.t_min, self._r.t_max)

    @property
    def blocks(self):
        return self._r.blocks

    def directory(self):
        return self._r.directory().reshape(-1, 4)

class Store2(Store):
    def __init__(self, path):
        self._r = _native.Store2Reader(os.fspath(path))

    @property
    def time_span(self):
        d = self.directory()
        return (int(d[0, 1]), None) if len(d) else (None, None)

    def directory(self):
        return self._r.directory().reshape(-1, 2)


def write2(path, events, width, height, level="max"):
    return _native.store2_write(os.fspath(path), _records(events), int(width), int(height), level)


def encode2(events, width, height, level="max"):
    return _native.store2_encode(_records(events), int(width), int(height), level)


def decode2(data):
    return _native.store2_decode(np.frombuffer(data, dtype=np.uint8)).view(DTYPE)


KERNEL2 = os.path.join(os.path.dirname(__file__), "oes2_decode.cu")
_GPU2 = {}


def decode2_gpu(data, groups=4, chunk=4096):
    import cupy as cp
    if groups not in _GPU2:
        k = cp.RawKernel(builtins.open(KERNEL2).read(), "oes2_decode", options=("-std=c++17", f"-DGROUPS={groups}"))
        k.max_dynamic_shared_size_bytes = 4 * groups * 2048 + 2 * groups * (1024 + 1025) + 2 * 4096
        _GPU2[groups] = k
    k = _GPU2[groups]
    wire = data if isinstance(data, cp.ndarray) else cp.asarray(np.frombuffer(data, dtype=np.uint8))
    head = wire[:16].get()
    if head[:8].tobytes() != b"OESTORE3":
        raise ValueError("not an OESTORE3 buffer")
    n = int(head[8:16].view(np.uint64)[0])
    nb = (n + 65535) // 65536
    out = cp.empty(2 * n + 2 * 65536, dtype=cp.uint64)
    status = cp.zeros(max(nb, 1), dtype=cp.int32)
    g = min(chunk, max(nb, 1))
    scratch = cp.empty(g * 5 * 65536, dtype=cp.uint16)
    for b0 in range(0, nb, g):
        k((min(g, nb - b0),), (16 * groups,), (wire, np.uint64(wire.size), np.uint64(n), np.uint64(nb), scratch, out, status, np.uint64(b0)), shared_mem=k.max_dynamic_shared_size_bytes)
    bad = np.flatnonzero(status.get())
    if len(bad):
        raise ValueError(f"OESTORE3 block {int(bad[0])} failed with code {int(status[int(bad[0])].get())}")
    return out[: 2 * n]


def encode_v6(events, width, height, mode="fast"):
    return _native.store6_encode(_records(events), int(width), int(height), mode)


def decode_v6(data):
    return _native.store6_decode(np.frombuffer(data, dtype=np.uint8)).view(DTYPE)


def write_v6(path, events, width, height, mode="fast"):
    return _native.store6_write(os.fspath(path), _records(events), int(width), int(height), mode)


encode_oestore6 = store6_encode = encode_v6
decode_oestore6 = store6_decode = decode_v6


class Store6(Store):
    def __init__(self, path):
        self._r = _native.Store6Reader(os.fspath(path))

    @property
    def time_span(self):
        return (None, None)

    def directory(self):
        return self._r.directory()


def open(path):
    with builtins.open(os.fspath(path), "rb") as f:
        magic = f.read(8)
    if magic == b"OESTORE6":
        return Store6(path)
    return Store2(path) if magic == b"OESTORE3" else Store(path)
