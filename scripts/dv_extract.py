#!/usr/bin/env python3
"""Reference reader: dv-processing's MonoCameraRecording on an AEDAT4 file -> 16-byte OpenEB EventCD records
(u16 x, u16 y, i16 p, 2 zero bytes, i64 t; LE), the same record as the OpenEB harness. Prints count and sha256.
usage: dv_extract.py in.aedat4 out.evcd [stream_name]"""
import sys, hashlib
import numpy as np
import dv_processing as dv

REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("pad", "<u2"), ("t", "<i8")])

def main():
    path, out = sys.argv[1], sys.argv[2]
    name = sys.argv[3] if len(sys.argv) > 3 else "events"
    r = dv.io.MonoCameraRecording(path)
    h, n = hashlib.sha256(), 0
    with open(out, "wb") as f:
        while True:
            b = r.getNextEventBatch(name)
            if b is None:
                break
            a = b.numpy()
            rec = np.zeros(len(a), REC)
            rec["x"], rec["y"], rec["p"], rec["t"] = a["x"], a["y"], a["polarity"], a["timestamp"]
            buf = rec.tobytes()
            f.write(buf); h.update(buf); n += len(a)
    print(f"events={n} sha256={h.hexdigest()}")

main()
