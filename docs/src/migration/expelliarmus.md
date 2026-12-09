# Migrating from expelliarmus

The same expelliarmus code runs on the SDK in exactly the same number of
lines. On EVT 2.0 and DAT, reading and chunking give exact output, and all
three tasks are faster.
On EVT 3.0 the SDK gives the correct timestamps: expelliarmus is wrong for
39,297,750 of 39,297,796 events, and the SDK matches OpenEB on all of them.

This page moves the three reading tasks of expelliarmus 1.1.12's README to the
Event Vision SDK (`import event_vision_sdk as evs`): read a whole file, read it in
chunks of N events, and read it in time windows. The scripts are in
`examples/migration/expelliarmus/`. Each task was run on three files with both
libraries and compared event by event; OpenEB 5.2 decided where they
disagreed.

## Call mapping

| expelliarmus 1.1.12 | Event Vision SDK | Notes |
|---|---|---|
| `Wizard(encoding="evt2" \| "evt3" \| "dat")` | nothing | `evs.read` and `evs.open` detect the format. `format="evt3"` forces one. |
| `Wizard(encoding=e).read(fpath)` | `evs.read(fpath, time_base="absolute")` | Returns `Events`; `np.asarray(events)` is a structured array. |
| `Wizard(..., fpath=f, chunk_size=n).read_chunk()` | `evs.open(f, time_base="absolute").stream(n_events=n)` | Same chunks. |
| `Wizard(..., fpath=f, time_window=w).read_time_window()` | `evs.open(f, time_base="absolute").stream(delta_t=w)` | Different window rule, see task 3. `w` is in µs on both sides. |
| `arr["t"], arr["x"], arr["y"], arr["p"]` | the same names | Field order and types differ, see below. |
| no AEDAT 4 reader | `evs.read("file.aedat4")` | |

## Task 1: read a whole file

```diff
--- expelliarmus/before_expelliarmus_read.py
+++ expelliarmus/after_expelliarmus_read.py
@@ -1,7 +1,7 @@
 import sys
 
 import numpy as np
-from expelliarmus import Wizard
+import event_vision_sdk as evs
 
-fpath, encoding, out = sys.argv[1], sys.argv[2], sys.argv[3]
-np.save(out, Wizard(encoding=encoding).read(fpath))
+fpath, out = sys.argv[1], sys.argv[2]
+np.save(out, evs.read(fpath, time_base="absolute"))
```

On EVT 2.0 and DAT both return the same events. On the README's own EVT 3.0
file, `pedestrians.raw`, they do not:

- `x`, `y` and `p` agree on all 39,297,796 events. `t` agrees on the first 46
  and differs on the other 39,297,750. At event 46, expelliarmus gives
  5,845,005 µs where the SDK gives 5,840,909 µs, 4,096 µs ahead.
- The SDK equals OpenEB 5.2 (`EventsIterator`) on all 39,297,796 events, all
  four fields, after OpenEB's constant time shift of 5,832,704 µs.
  expelliarmus differs from OpenEB on the same 39,297,750 timestamps.

## Task 2: read in chunks of N events

```diff
--- expelliarmus/before_expelliarmus_chunks.py
+++ expelliarmus/after_expelliarmus_chunks.py
@@ -2,12 +2,12 @@
 import sys
 
 import numpy as np
-from expelliarmus import Wizard
+import event_vision_sdk as evs
 
-fpath, encoding, out = sys.argv[1], sys.argv[2], sys.argv[3]
+fpath, out = sys.argv[1], sys.argv[2]
 
 rows, digests = [], []
-for chunk in Wizard(encoding=encoding, fpath=fpath, chunk_size=8192).read_chunk():
+for chunk in evs.open(fpath, time_base="absolute").stream(n_events=8192):
     rows.append((len(chunk), chunk["t"][0], chunk["t"][-1]))
     digests.append(hashlib.sha1(np.stack([chunk[k].astype(np.int64) for k in "xypt"]).tobytes()).hexdigest())
 np.savez(out, rows=rows, digests=digests)
```

## Task 3: read in time windows

```diff
--- expelliarmus/before_expelliarmus_windows.py
+++ expelliarmus/after_expelliarmus_windows.py
@@ -2,12 +2,12 @@
 import sys
 
 import numpy as np
-from expelliarmus import Wizard
+import event_vision_sdk as evs
 
-fpath, encoding, out = sys.argv[1], sys.argv[2], sys.argv[3]
+fpath, out = sys.argv[1], sys.argv[2]
 
 rows, digests = [], []
-for chunk in Wizard(encoding=encoding, fpath=fpath, time_window=5).read_time_window():
+for chunk in evs.open(fpath, time_base="absolute").stream(delta_t=5):
     rows.append((len(chunk), chunk["t"][0], chunk["t"][-1]))
     digests.append(hashlib.sha1(np.stack([chunk[k].astype(np.int64) for k in "xypt"]).tobytes()).hexdigest())
 np.savez(out, rows=rows, digests=digests)
```

`delta_t=5` is 5 µs. The expelliarmus README says `time_window` is in
milliseconds; its code uses microseconds. For 5 ms write `delta_t=5000`.

The two libraries cut windows by different rules, so the windows differ even
where every event is the same:

- expelliarmus starts a window at its first event's timestamp `T` and closes it
  on the first event with `t >= T + w`, which it puts in the closing window.
  On `spinner.dat` its first window holds 47 events from 0 to 5 µs.
- The SDK cuts a fixed grid of half-open windows
  `[k * delta_t, (k + 1) * delta_t)` and skips empty ones
  (`skip_empty=False` keeps them; `start_ts` moves the grid). On
  `spinner.dat` its first window holds 46 events from 0 to 4 µs.

On the EVT 3.0 file, expelliarmus stops early: its windows hold 691,869 of
39,297,796 events, 1.8% of the file. The SDK windows hold all of them.

## Measured

Files: `sparklers.raw` (EVT 2.0, 521,252 events), `spinner.dat` (DAT,
54,165,303 events) and `pedestrians.raw` (EVT 3.0, 39,297,796 events). Time is
the wall time of the whole script, Python start-up and saving included, median
of 3 runs pinned to 4 cores (`examples/migration/measure.py`). Lines are
physical non-blank lines, both sides formatted with `black -l 120`.

| Task | File | Lines | Time (s) | Same output |
|---|---|---|---|---|
| Read | EVT 2.0 | 5 → 5 | 0.087 → 0.052 | Yes: 521,252 of 521,252 events, all four fields |
| Read | DAT | 5 → 5 | 0.293 → 0.227 | Yes: 54,165,303 of 54,165,303 |
| Read | EVT 3.0 | 5 → 5 | 0.668 → 0.286 | `t` differs on 39,297,750 events; the SDK equals OpenEB on all (task 1) |
| Chunks of 8192 | EVT 2.0 | 10 → 10 | 0.093 → 0.066 | Yes: 64 of 64 chunks |
| Chunks of 8192 | DAT | 10 → 10 | 1.673 → 1.468 | Yes: 6,612 of 6,612 chunks |
| Chunks of 8192 | EVT 3.0 | 10 → 10 | 1.422 → 1.111 | 4,798 chunks on both sides; `t` differs as in the read row |
| 5 µs windows | EVT 2.0 | 10 → 10 | 0.372 → 0.149 | Same 521,252 events; 16,605 windows → 18,015 (task 3) |
| 5 µs windows | DAT | 10 → 10 | 19.22 → 5.88 | Same 54,165,303 events; 1,000,466 windows on both sides, boundaries differ |
| 5 µs windows | EVT 3.0 | 10 → 10 | 2.12 → 22.23 | expelliarmus stops at 691,869 events (116,583 windows); the SDK reads all 39,297,796 (4,505,155 windows) |

The line counts are equal because expelliarmus' constructor already takes the
file, chunk size and window in one call. The SDK drops the `encoding`
argument, not a line. The EVT 3.0 window time is not comparable: expelliarmus
reads 1.8% of the file.

## Behaviour changes to know

- **Time base.** `evs.read` and `evs.open` count `t` from the file's first time base by default.
  expelliarmus returns the timestamps stored in the file; `time_base="absolute"`
  gives the same.
- **Field order and types.** expelliarmus: `t <i8, x <i2, y <i2, p u1`. SDK:
  `x <u2, y <u2, p <i2, t <i8`, OpenEB's layout. Code that uses field names
  keeps working; code that unpacks a row as `(t, x, y, p)` must change to
  `(x, y, p, t)`.
- **No encoding argument.** The format comes from the file.
- **Windows.** Fixed grid, half-open, empty windows skipped (task 3).

## Reproduce

```
python before_expelliarmus_read.py pedestrians.raw evt3 before.npy
python after_expelliarmus_read.py pedestrians.raw after.npy
```

The chunk and window scripts take the same arguments and write per-chunk
lengths, first and last timestamps, and a SHA-1 of the `x, y, p, t` columns.
