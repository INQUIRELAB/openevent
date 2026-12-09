#!/usr/bin/env python3
"""Reference reader: HDF5 library + Prophesee's ECF plugin (hdf5_ecf b982d90, built in user space) on a Prophesee .hdf5 file
-> 16-byte OpenEB EventCD records (u16 x, u16 y, i16 p, pad, i64 t; LE). Prints count and sha256.
Needs HDF5_PLUGIN_PATH and LD_LIBRARY_PATH pointing at the plugin directory. usage: h5_extract.py in.hdf5 out.evcd"""
import sys, hashlib
import h5py, numpy as np
REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("pad", "<u2"), ("t", "<i8")])
f = h5py.File(sys.argv[1], "r")
d = f["CD/events"]
h, n = hashlib.sha256(), 0
with open(sys.argv[2], "wb") as o:
    for i in range(0, len(d), 1 << 20):
        a = d[i:i + (1 << 20)]
        r = np.zeros(len(a), REC)
        r["x"], r["y"], r["p"], r["t"] = a["x"], a["y"], a["p"], a["t"]
        b = r.tobytes(); o.write(b); h.update(b); n += len(a)
print(f"events={n} sha256={h.hexdigest()}")
