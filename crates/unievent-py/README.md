# OpenEvent for Python

`import openevent` gives you the OpenEvent event-camera suite: one call opens 18 event-camera format and layout variants, events reach PyTorch, NumPy and JAX through zero-copy DLPack, a pinned model zoo runs causally through `step()`, and the same models serve files, live sensors and ROS 2 topics against a physical-time deadline. The decoders are the native Rust ones.

```python
import numpy as np
import openevent as oe

rec = oe.open(oe.sample_evt3_path())            # format detected from the bytes
ev = rec.read()                                 # 28300 events
vox = np.from_dlpack(oe.represent(ev, "voxel_grid", bins=5, output="dlpack"))   # (5, 240, 304) float32
print(rec.ledger().events_lost)                 # what the file could not deliver, as an interval

for w in oe.stream(oe.sample_evt3_path(), window_ms=50, max_windows=2):
    print(w)

import openevent.compat.tonic as tonic          # the Tonic 1.7 API on vectorized kernels
print(oe.models.list()[:4], oe.datasets.list())
```

## Install

The distribution is named `event-vision-sdk`; the import name is `openevent`. It is one abi3 wheel for CPython 3.9 and newer and needs NumPy 1.23 or newer.

```sh
pip install ./event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_x86_64.whl
pip install "./event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_x86_64.whl[zoo]"   # with the model zoo
```

Extras: `[torch]`, `[zoo]`, `[datasets]`, `[train]`, `[tonic]`, `[polars]`, `[pyarrow]`, `[duckdb]`. On other platforms, build from source with Rust 1.91 or newer: `maturin develop --release` in this folder.

## What is inside

- `openevent.open`, `read`, `stream`: every registered reader, with a loss ledger on every read.
- `openevent.represent`, `to_dlpack`: voxel grids, histograms and time surfaces; zero-copy export.
- `openevent.compat.tonic`: drop-in Tonic transforms, bit-exact on 128 of 128 test cases.
- `openevent.models`, `openevent.datasets`: model cards with checkpoint digests and saved input descriptions; dataset manifests and split audits.
- `openevent.stream`, `openevent.serve`: files, shared-memory rings, ROS 2 bags and topics; Bit-Deficit multi-camera serving.
- `openevent` command: `info`, `formats`, `convert`, `inspect`, `audit`, `bench`.

Full documentation, benchmarks and the paper: <https://github.com/INQUIRELAB/openevent>. Licensed under Apache-2.0.
