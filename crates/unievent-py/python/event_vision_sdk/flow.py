import numpy as np

from ._native import NormalFlowCpu

__all__ = ["NormalFlowCpu", "normal_flow"]


def normal_flow(x, y, p, t, width, height, quantum_us=32, threads=1):
    f = NormalFlowCpu(width, height, quantum_us)
    fx, fy = f(np.ascontiguousarray(x, dtype=np.uint16), np.ascontiguousarray(y, dtype=np.uint16), np.ascontiguousarray(p, dtype=np.uint8), np.ascontiguousarray(t, dtype=np.uint64), threads=threads)
    ok = fx != np.iinfo(np.int32).min
    k = f.px_per_s
    return np.where(ok, fx * k, np.nan), np.where(ok, fy * k, np.nan)
