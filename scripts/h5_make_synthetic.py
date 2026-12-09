#!/usr/bin/env python3
"""Writes Prophesee-style HDF5 files with the real ECF encoder (libhdf5 + hdf5_ecf plugin) from synthetic events chosen to
reach every ECF coding variant, and the matching 16-byte-record .evcd of the source events.
usage: h5_make_synthetic.py OUTDIR   (needs HDF5_PLUGIN_PATH / LD_LIBRARY_PATH like h5_extract.py)"""
import sys, os
import h5py, numpy as np
DT = np.dtype({"names": ["x", "y", "p", "t"], "formats": ["<u2", "<u2", "<i2", "<i8"], "offsets": [0, 2, 4, 8], "itemsize": 16})  # as in Prophesee files
REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("pad", "<u2"), ("t", "<i8")])
rng = np.random.default_rng(7)

def mk(n, kind):
    ev = np.zeros(n, DT)
    t = np.cumsum(rng.integers(0, 3, n)).astype(np.int64) + 1000
    if kind == "random":
        ev["x"], ev["y"], ev["p"] = rng.integers(0, 1280, n), rng.integers(0, 720, n), rng.integers(0, 2, n)
    elif kind == "rows":            # runs of the same y and neighbouring x (masked-x variant)
        y = np.repeat(rng.integers(0, 720, n // 8 + 1), 8)[:n]
        x = (np.repeat(rng.integers(0, 1200, n // 8 + 1), 8)[:n] + np.tile(np.arange(8), n // 8 + 1)[:n]) % 1280
        ev["x"], ev["y"], ev["p"] = x, y, np.repeat(rng.integers(0, 2, n // 50 + 1), 50)[:n]
    elif kind == "gaps":            # huge timestamp deltas (escape coding) and long equal-time runs
        t = np.cumsum(np.where(rng.random(n) < 0.01, rng.integers(1 << 20, 1 << 40, n), rng.integers(0, 2, n))).astype(np.int64)
        ev["x"], ev["y"], ev["p"] = rng.integers(0, 640, n), rng.integers(0, 480, n), rng.integers(0, 2, n)
    elif kind == "same":            # everything at one pixel, one time (long runs > 15 / > 31 / > 127)
        ev["x"], ev["y"], ev["p"] = 17, 33, 1
        t = np.full(n, 5000, np.int64)
    ev["t"] = t
    return ev

cases = [("random_100k", 100_000, "random"), ("rows_70k", 70_001, "rows"), ("gaps_50k", 50_000, "gaps"), ("same_40k", 40_000, "same"),
         ("tiny_1", 1, "random"), ("tiny_3", 3, "random"), ("tiny_5", 5, "rows"), ("exact_chunk", 16384, "random"), ("chunk_plus_1", 16385, "rows")]
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for name, n, kind in cases:
    ev = mk(n, kind)
    with h5py.File(f"{out}/{name}.hdf5", "w") as f:
        f.attrs["geometry"] = "1280x720"
        f.attrs["generation"] = "3.0"
        d = f.create_dataset("CD/events", shape=(n,), maxshape=(None,), dtype=DT, chunks=(16384,), compression=36559)
        d[:] = ev
    r = np.zeros(n, REC)
    r["x"], r["y"], r["p"], r["t"] = ev["x"], ev["y"], ev["p"], ev["t"]
    r.tofile(f"{out}/{name}.src.evcd")
    print(name, n)
