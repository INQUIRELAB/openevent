# PyTorch tensors and datasets

Install the optional dependency alongside a built wheel:

```bash
python -m pip install './event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_x86_64.whl[torch]'
```

Use the wheel for your platform. A plain `import event_vision_sdk` requires only
NumPy. Accessing `event_vision_sdk.torch` without PyTorch raises an error naming
the `event-vision-sdk[torch]` extra.

```python
import event_vision_sdk as evs, torch
ev = evs.open("rec.raw").read()
t = torch.from_dlpack(ev.x)
ds = evs.torch.EventDataset(["rec.raw"], window_us=50_000,
                           transform=evs.repr.voxel(bins=5))
loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4)
```

Put DataLoader construction inside `if __name__ == "__main__":` in a
script that uses spawned workers. Files in a batch need matching sensor
geometry and representation shapes.

## Event columns as tensors

The `x`, `y`, `p` and `t` columns implement DLPack, NumPy's array interface
and Python's buffer protocol. NumPy columns share the event storage and stay
read-only. Event storage is immutable and native readers use it without the
GIL, while PyTorch writes through imported tensors whatever read-only flag a
DLPack capsule carries. So `torch.from_dlpack` on a column returns a tensor
with its own contiguous copy, and in-place tensor operations never change the
events. `copy=False` is refused.

```python
column = ev.t
tensor = torch.from_dlpack(column)
assert tensor.data_ptr() != column.__array_interface__["data"][0]
tensor.sub_(tensor[0].item())  # changes only the tensor
```

`torch.from_numpy(ev.t)` and `torch.as_tensor(ev.t)` do not go through
DLPack and ignore NumPy's read-only flag. By default `ev.t` is a copy, so
a write through such a tensor changes only that copy. With
`EVENT_VISION_SDK_SEAL=1` on Linux the tensor shares the storage, and
every column buffer is sealed read-only at the page level before NumPy
sees it, so a write through such a tensor stops the process with a
segmentation fault instead of changing the events. Use `take` to hand
the storage over.

To give the storage to PyTorch, usually with no copy, hand it over:

```python
ev = evs.read("rec.raw", layout="soa")
tensors = evs.torch.take(ev)   # {"x", "y", "p", "t"}, writable, same memory
tensors["t"].sub_(tensors["t"][0].item())
```

`take` succeeds only when nothing else shares the storage: no NumPy view,
slice, Arrow export or stream. It raises `BufferError` otherwise. After it,
`ev` refuses every read, so the memory belongs to the tensors alone and
the read-only views elsewhere stay honest. Structured events hand over
strided tensors over the 16-byte records. `Events.take()` returns the same
handover as writable NumPy arrays. One case copies: storage that a `fork`
froze while it was double-mapped (the read-only alias and the private
mapping) is copied once into memory of this process, and the copy is handed
over, so a write never reaches pages the child shows.

The original event dtypes are retained. In structured layout, polarity is
`int16`; in column layout it is `uint8`. Coordinates are `uint16` and time
is `int64` microseconds.

## Windows and ledgers

`EventDataset` is map-style. Choose exactly one of `window_us` and
`n_events`. Time windows are half-open; a count window retains its final
partial batch. The dataset indexes recordings with a bounded pass and
opens its reader inside each process. Moving backwards through the index
replays a reader when the format has no seek operation.

Time windows align to multiples of `window_us` in the selected time base.
Empty windows are skipped. Regressing timestamps raise an error in time
mode; count windows retain file order. `read_events` sets the decoder
batch size. `max_window_events` bounds a sample and raises an error when
a window exceeds it, so a large burst cannot silently split a sample.

`IterableEventDataset` reads windows as a stream and assigns work across
DataLoader workers. Each worker opens its own reader. Both datasets keep
the loss ledger attached when a transform is applied. A sample's ledger
is JSON so the default DataLoader collator retains its fields without
requiring a custom Python object transport.

```python
import json
sample = ds[0]
voxels = sample["data"]
ledger = json.loads(sample["ledger"])
print(sample["event_count"], sample["ledger_scope"])
```

Read `ledger_scope` before interpreting a sample's ledger. A file ledger
describes the complete recording; a cumulative ledger describes the
reader's progress at emission. These ledgers are not independent loss
counts to add across windows. AEDAT4 and HDF5 require a preliminary pass
to obtain a complete ledger before emitting samples.

Streaming cumulative snapshots may include decoder read-ahead. The last
sample carries EOF accounting and has `ledger_complete=True`. Empty
recordings produce no samples; inspect the map dataset's `file_ledgers`
to retain their file accounting. Iterable workers decode independently,
including windows assigned to another worker, so extra workers also
increase file I/O.

Raw windows have variable lengths. Use `batch_size=None` or a custom
collator for them. A representation transform produces a fixed shape
when geometry and parameters match:

```python
stream = evs.torch.IterableEventDataset(
    ["rec.raw"], n_events=10_000, transform=evs.repr.event_count())
loader = torch.utils.data.DataLoader(stream, batch_size=8, num_workers=4)
```

## Representation transforms

`evs.repr.voxel`, `evs.repr.event_count` and `evs.repr.time_surface` are
pickleable transform factories. They call the SDK's existing
representations and share each dense NumPy result with its tensor. Their
parameters have the same meaning as `evs.represent`. Sparse voxel output
requires sparse tensor indices and may allocate during conversion.

The runnable example is `examples/python/torch_quickstart.py`. From the
repository root, run:

```bash
python examples/python/torch_quickstart.py
```

With its bundled gate fixture it prints:

```text
events=3 columns=4 copied=True alive=True
batch=(8, 5, 480, 640) samples=8 ledgers=8
iterable_events=3 ledger=True
```

The notebook `examples/python/torch_quickstart.ipynb` installs a wheel in
its first cell and includes a small gate recording. In Colab, select the
wheel when prompted. For local execution, set `EVENT_VISION_SDK_WHEEL` to its
absolute path before starting the kernel.

## Receipts: proving what the model saw

`receipt=True` on a dataset adds a `"receipt"` to every sample: the source
file, the reader options, the event range, the representation and a SHA-256
of the tensor. `collate` and `collate_packed` keep the receipts as a list,
one per sample, so a batch can be checked row by row before training or
after a run.

```python
from event_vision_sdk.receipt import verify, reproduce
ds = evs.torch.EventDataset("rec.raw", window_us=50_000, receipt=True)
batch = evs.torch.collate([ds[i] for i in range(4)])
assert verify(batch["data"], batch["receipt"])["ok"]
assert reproduce(batch["receipt"][0])["ok"]
```

`verify` needs only NumPy; `reproduce` re-reads the file and recomputes the
tensor. The fields and hash rules are in
[Tensor receipts](../reference/receipts.md).
