# Migrating from Tonic

## Drop-in bit-exact compatibility (`openevent.compat.tonic`)

For existing Tonic pipelines, swap the import line to
`import openevent.compat.tonic as tonic`:

```python
import openevent as oe
import openevent.compat.tonic as tonic

events = tonic.from_events(oe.open(oe.sample_evt3_path()).read())
transform = tonic.transforms.Compose([
    tonic.transforms.Denoise(filter_time=10_000),
    tonic.transforms.ToFrame(sensor_size=(304, 240, 2), n_time_bins=4),
])
frames = transform(events)
```

`openevent.compat.tonic` follows the Tonic 1.7 API on OpenEvent's vectorized
kernels and reproduces Tonic 1.7.0 outputs bit for bit on **128 of 128** parity
test cases (38–66× faster filtering and 18–45× faster voxel grids than Tonic).

## Porting directly to native OpenEvent APIs

If you prefer to rewrite Tonic code directly against OpenEvent's native
low-level APIs (`import event_vision_sdk as evs`), the same Tonic pipeline runs
in the same number of lines (within one line on each task) and is much faster.
Loading reads all 10,000 N-MNIST test samples identically. The native
`evs.ops.denoise_neighbour` path takes 3.00 s instead of 48.20 s (16× faster)
and the full pipeline 6.31 s instead of 55.35 s; note that unlike
`openevent.compat.tonic.transforms.Denoise` (which matches Tonic bit for bit),
the native `evs.ops.denoise_neighbour` starts with empty history and differs
from Tonic on 6 of 10,000 samples (explained under Task 2 below).

This page moves the three steps of Tonic 1.7's README quickstart to the Event
Vision SDK (`import event_vision_sdk as evs`): load the N-MNIST test set, apply
`Denoise(filter_time=10000)`, and turn each sample into `ToFrame(time_window=3000)`
frames behind a `DataLoader` with `PadTensors`. The scripts are in
`examples/migration/tonic/`. Both sides were run on all 10,000 N-MNIST test
samples and compared sample by sample.

## Call mapping

| Tonic 1.7 | Event Vision SDK | Notes |
|---|---|---|
| `tonic.datasets.NMNIST(save_to=root, train=False)` | `evs.datasets.NMNIST(root, split="test", transform=evs.tonic.to_tonic)` | Same 10,000 samples, same order, same labels. |
| `transform=...` on the dataset | `transform=...` on the dataset | The SDK calls it with the sample's `Events`. |
| sample as a structured array | `evs.tonic.to_tonic(events)` | The same array the SDK decoded, not a copy. Fields `x, y, p, t` instead of `x, y, t, p`. |
| `transforms.Denoise(filter_time=10000)` | `evs.ops.denoise_neighbour(e, neighbourhood="cross", window=10000)` | Not identical, see task 2. |
| `transforms.ToFrame(sensor_size=..., time_window=3000)` | `evs.repr.frames(e, window_us=3000)` | Same frames. Sensor size comes from the events. |
| `transforms.Compose([a, b])` | `lambda e: b(a(e))` | |
| `tonic.collation.PadTensors(batch_first=True)` | `evs.torch.pad_collate` | Also returns each sample's frame count. |

The SDK looks for the zip at `<root>/n-mnist/test.zip`; Tonic keeps it at
`<root>/NMNIST/test.zip`. It is the same file. Link the folder
(`ln -s NMNIST <root>/n-mnist`) to reuse a Tonic download, or pass
`download=True`.

## Task 1: load the dataset

```diff
--- tonic/before_tonic_dataset.py
+++ tonic/after_tonic_dataset.py
@@ -2,10 +2,10 @@
 import sys
 
 import numpy as np
-import tonic
+import event_vision_sdk as evs
 
 root, out = sys.argv[1], sys.argv[2]
-testset = tonic.datasets.NMNIST(save_to=root, train=False)
+testset = evs.datasets.NMNIST(root, split="test", transform=evs.tonic.to_tonic)
 
 digests, counts, targets = [], [], []
 for events, target in testset:
@@ -13,4 +13,4 @@
     digests.append(hashlib.sha1(columns.tobytes()).hexdigest())
     counts.append(len(events))
     targets.append(target)
-np.savez(out, names=testset.data, digests=digests, counts=counts, targets=targets)
+np.savez(out, names=testset.files, digests=digests, counts=counts, targets=targets)
```

Without `transform=`, `evs.datasets.NMNIST` returns cached count images
instead of events (see the datasets reference).

## Task 2: Denoise

```diff
--- tonic/before_tonic_denoise.py
+++ tonic/after_tonic_denoise.py
@@ -2,14 +2,15 @@
 import sys
 
 import numpy as np
-import tonic
+import event_vision_sdk as evs
 
 root, out = sys.argv[1], sys.argv[2]
-testset = tonic.datasets.NMNIST(save_to=root, train=False, transform=tonic.transforms.Denoise(filter_time=10000))
+denoise = lambda e: evs.ops.denoise_neighbour(e, neighbourhood="cross", window=10000)
+testset = evs.datasets.NMNIST(root, split="test", transform=denoise)
 
 digests, counts = [], []
 for events, target in testset:
     columns = np.stack([events[k].astype(np.int64) for k in ("x", "y", "t", "p")])
     digests.append(hashlib.sha1(columns.tobytes()).hexdigest())
     counts.append(len(events))
-np.savez(out, names=testset.data, digests=digests, counts=counts)
+np.savez(out, names=testset.files, digests=digests, counts=counts)
```

`neighbourhood="cross"` is Tonic's neighbourhood: the pixels left, right,
above and below. The default, `"block"`, uses all 8 neighbours.

The outputs differ, for two reasons:

- **Start of each sample.** Tonic's `denoise_numpy` fills its per-pixel memory
  with `filter_time` instead of "never seen", so for the first 10,000 µs of
  every sample each event finds a "recent" neighbour and is kept. Over the test
  set Tonic keeps 138,321 events that the SDK drops; every one has
  `t < 10000`. The SDK starts with no history, which is what Tonic's docstring
  describes.
- **Boundary.** Tonic counts a neighbour that fired less than `filter_time`
  ago. The SDK also counts one exactly `window` µs ago. That keeps 175 events
  (in 174 samples) that Tonic drops. `window=9999` gives Tonic's boundary:
  those 175 events go, and the SDK keeps nothing Tonic drops.

For bit-exact Tonic 1.7.0 parity on `Denoise` (including its start-up
pass-through and strict `< filter_time` boundary) without installing Tonic, use
`openevent.compat.tonic.transforms.Denoise(filter_time=10000)`. Alternatively,
if Tonic is installed, you can run Tonic's own filter directly on SDK events:

```python
import tonic
import event_vision_sdk as evs

denoise = tonic.transforms.Denoise(filter_time=10000)
transform = lambda e: evs.repr.frames(denoise(evs.tonic.to_tonic(e)), window_us=3000, geometry=(34, 34))
```

With this transform the task 3 script gives Tonic's frames on 10,000 of
10,000 samples.

## Task 3: frames behind a DataLoader

```diff
--- tonic/before_tonic_frames.py
+++ tonic/after_tonic_frames.py
@@ -2,18 +2,17 @@
 import sys
 
 import numpy as np
-import tonic
+import event_vision_sdk as evs
 from torch.utils.data import DataLoader
 
 root, out = sys.argv[1], sys.argv[2]
-denoise = tonic.transforms.Denoise(filter_time=10000)
-to_frame = tonic.transforms.ToFrame(sensor_size=tonic.datasets.NMNIST.sensor_size, time_window=3000)
-testset = tonic.datasets.NMNIST(save_to=root, train=False, transform=tonic.transforms.Compose([denoise, to_frame]))
-testloader = DataLoader(testset, batch_size=10, collate_fn=tonic.collation.PadTensors(batch_first=True))
+transform = lambda e: evs.repr.frames(evs.ops.denoise_neighbour(e, neighbourhood="cross", window=10000), window_us=3000)
+testset = evs.datasets.NMNIST(root, split="test", transform=transform)
+testloader = DataLoader(testset, batch_size=10, collate_fn=evs.torch.pad_collate)
 
 digests = []
-for frames, targets in testloader:
+for frames, targets, *_ in testloader:
     for f in frames.numpy().astype(np.int16):
         n = len(f) - np.argmax(f.reshape(len(f), -1).any(1)[::-1])
         digests.append(hashlib.sha1(f[:n].tobytes()).hexdigest())
-np.savez(out, names=testset.data, digests=digests)
+np.savez(out, names=testset.files, digests=digests)
```

`evs.repr.frames(e, window_us=w)` cuts windows from the first event, keeps only
full windows, and returns `(n, 2, 34, 34)` like `ToFrame(time_window=w)`.
`include_incomplete=True` keeps the last partial window. `pad_collate` pads
with zero frames at the end, like `PadTensors`, and adds a third item: the
frame count of each sample.

## Measured

Data: the N-MNIST test split, 10,000 samples, 42,036,067 events. Time is the
wall time of the whole script, Python start-up included, median of 3 runs
pinned to 4 cores (`examples/migration/measure.py`). Lines are physical
non-blank lines, both sides formatted with `black -l 120`.

| Task | Lines | Time (s) | Same output |
|---|---|---|---|
| Load the dataset | 13 → 13 | 2.37 → 2.27 | Yes: 10,000 of 10,000 samples, `x, y, t, p` and labels |
| `Denoise` | 12 → 13 | 48.20 → 3.00 | 6 of 10,000 samples. Tonic keeps 39,064,669 events, the SDK 38,926,523 (task 2) |
| `Denoise` + `ToFrame` + `DataLoader` | 16 → 15 | 55.35 → 6.31 | 6 of 10,000, all from `Denoise`. With Tonic's filter on the SDK events: 10,000 of 10,000 |

Loading is one call on both sides. The denoise script is one line longer
because the SDK names the 4-pixel neighbourhood, which pushes the call onto its
own line.

## Behaviour changes to know

- **Denoise.** No start-up pass-through, and a neighbour exactly `window` µs
  old counts (task 2).
- **Frame type.** A sample's frames are `float32`; `ToFrame` gives `int16`.
  Batches are `float32` on both sides, because `PadTensors` pads with `float32`
  zero frames. `evs.repr.frames(..., dtype=np.int16)` keeps `int16`.
- **Field order.** `evs.tonic.to_tonic` gives `x, y, p, t`; Tonic's N-MNIST
  arrays are `x, y, t, p`. Code that uses field names keeps working.
- **No cache with `transform=`.** The dataset reads and transforms each sample
  on every access, as Tonic does.

## Reproduce

```
python before_tonic_frames.py <root> before.npz
python after_tonic_frames.py <root> after.npz
```

`<root>` holds `NMNIST/test.zip` and `NMNIST/Test/<label>/<id>.bin` for Tonic,
and `n-mnist/test.zip` for the SDK. Each script writes the file names and one
SHA-1 per sample.
