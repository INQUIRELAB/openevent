#!/usr/bin/env python3
import importlib
import sys
import time
from pathlib import Path

args = sys.argv[1:]
arrow = bool(args) and args[0] == "--arrow"
if arrow:
    args = args[1:]
if len(args) < 2:
    sys.exit("usage: smoke.py [--arrow] <import-name> <event file>...")
name, files = args[0], [Path(f) for f in args[1:]]
t0 = time.perf_counter()
ev = importlib.import_module(name)
print(f"import {name} {ev.__version__} {time.perf_counter() - t0:.3f} s from {Path(ev.__file__).parent}")
failed = 0
for f in files:
    t0 = time.perf_counter()
    try:
        rec = ev.open(str(f))
        n = 0
        for chunk in rec.stream(delta_t=10_000):
            n += len(chunk)
        lost = rec.ledger().events_lost
    except Exception as exc:
        failed += 1
        print(f"FAIL {f.name}: {type(exc).__name__}: {exc}")
        continue
    if n == 0:
        failed += 1
        print(f"FAIL {f.name}: 0 events")
        continue
    print(f"read {f.name} {n} events lost={lost} {time.perf_counter() - t0:.3f} s")
    if arrow:
        arrow = False
        try:
            import polars as pl
            import pyarrow as pa
            import pyarrow.compute as pc
            events = ev.read(str(f), layout="soa")
            table, frame = pa.table(events), pl.DataFrame(events)
            want = int(events.x.astype("int64").sum())
            got = (table.num_rows, frame.height, pc.sum(table["x"]).as_py(), int(frame["x"].cast(pl.Int64).sum()))
            if got != (n, n, want, want):
                raise ValueError(f"rows and sum(x) {got}, expected {(n, n, want, want)}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {f.name} through pyarrow and polars: {type(exc).__name__}: {exc}")
            continue
        print(f"arrow {f.name} {n} rows in pyarrow {pa.__version__} and polars {pl.__version__}")
sys.exit(1 if failed else 0)
