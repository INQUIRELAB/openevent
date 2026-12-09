#!/usr/bin/env python3
"""Writes an AEDAT4 file with dv-processing's own MonoCameraWriter from a 16-byte-record .evcd (OpenEB-decoded events).
usage: dv_make_aedat4.py in.evcd out.aedat4 WIDTH HEIGHT NONE|LZ4|LZ4_HIGH|ZSTD|ZSTD_HIGH [events_per_call]"""
import sys
import numpy as np
import dv_processing as dv

REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("pad", "<u2"), ("t", "<i8")])

def main():
    src, out, w, h, comp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    step = int(sys.argv[6]) if len(sys.argv) > 6 else 50_000
    cfg = dv.io.MonoCameraWriter.EventOnlyConfig("evs_test_file", (w, h), getattr(dv.CompressionType, comp))
    wr = dv.io.MonoCameraWriter(out, cfg)
    ev = np.fromfile(src, REC)
    for i in range(0, len(ev), step):
        s = dv.EventStore()
        for r in ev[i:i + step]:
            s.push_back(int(r["t"]), int(r["x"]), int(r["y"]), bool(r["p"]))
        wr.writeEvents(s)
    del wr
    print(f"wrote {len(ev)} events to {out} compression={comp}")

main()
