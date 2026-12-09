# Bridges to PyTorch, Lightning, Hugging Face, Arrow, Tonic, OpenEB and ROS 2

Each bridge is one import away and needs only its own library. Install the
extras you use alongside a built wheel:

```bash
python -m pip install './event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_x86_64.whl[torch,lightning,hf,tonic]'
```

The examples below assume `import openevent as oe` (also importable as `event_vision_sdk`).

| Bridge | Extra | One line |
|---|---|---|
| PyTorch | `torch` | `loader = DataLoader(oe.torch.EventDataset("rec.raw", window_us=10_000), batch_size=8, collate_fn=oe.torch.collate)` |
| Lightning | `lightning` | `trainer.fit(model, datamodule=oe.lightning.EventDataModule("train.raw", val="val.raw", window_us=50_000, batch_size=8))` |
| Hugging Face | `hf` | `ds = oe.hf.to_dataset("rec.raw", window_us=10_000).with_format("torch")` |
| Arrow | `pyarrow` | `table = oe.arrow.to_arrow(oe.open("rec.raw").read())` |
| Tonic | `tonic` | `frames = oe.tonic.Apply(tonic.transforms.ToFrame(sensor_size=(34, 34, 2), n_time_bins=3))(oe.open("00004.bin", format="nmnist").read())` |
| OpenEB | none | `from event_vision_sdk.openeb import EventsIterator` |
| ROS 2 / MCAP | none | `oe.write("rec.mcap", events, format="ros2"); events = oe.read("rec.mcap")` |

## PyTorch

`EventDataset` indexes windows once and reads them on demand; `IterableEventDataset`
streams and shards windows across DataLoader workers by window number. With
`num_workers=2` and `persistent_workers=True` each window arrives exactly once
per epoch and equals the single-process sample. `oe.torch.take(events)` hands
over the event storage as writable tensors without a copy; it refuses while a
NumPy view, slice or stream still shares the storage.

Workers pay off when the per-window transform is expensive. Reading raw windows
with no transform is fast enough that worker start-up and inter-process
transfer can cost more than they save.

## Lightning

`EventDataModule(train, val=None, test=None, predict=None, ...)` takes file
paths, lists of paths or ready datasets. A split you leave out has no
dataloader hook, so `Trainer` skips that loop the same way it does for a
`LightningDataModule` that never defined it. `setup(stage)` builds only the
splits that stage needs.

## Tonic

`oe.tonic.Apply(transform)` runs any Tonic transform or `Compose` on SDK
events. `oe.tonic.Transform(sdk_transform, sensor_size=...)` puts an SDK
transform such as `event_vision_sdk.transforms.FlipX(p=1.0)` inside a Tonic `Compose`
and returns Tonic's own dtype. `to_tonic` copies by default, so a transform
that writes into its input never touches the SDK's events; `copy=False` returns
a read-only view of the same storage. Headerless N-MNIST `.bin` files need
`format="nmnist"`.

## OpenEB

`event_vision_sdk.openeb.EventsIterator` takes the arguments of
`metavision_core.event_io.EventsIterator` (`delta_t`, `n_events`, `mode`,
`start_ts`, `max_duration`) and yields the same `EventCD`-layout arrays, so
existing OpenEB loops run unchanged after the import swap.

## ROS 2 and MCAP

`oe.write(path, events, format="ros2")` writes a ROS 2 MCAP file of event
messages that `rosbags` and `mcap-ros2-support` read; `oe.read(path)` reads
SDK-written and third-party bags back with nanosecond timestamps kept.
