# Gallery

Every recipe and every bridge as a short snippet, with what it prints. The snippets on this page run top to bottom
in one Python session, and the docs' example runner (`docs/tools/run_examples.py`) executes each one. They read
OpenEB's public sample recording `sparklers.raw` (EVT 2.0, 640 x 480, 521,252 events over 96 ms) and one N-MNIST
test file, `00004.bin`.

## Recipes

### Read any file

```python
{{#include ../../examples/recipes/read_any.py}}
```

Prints one line per file: format, sensor size, event count, time span and whether the read is clean except declared.
The [Quickstart](quickstart.md#2-read-any-file) shows the output on seven files.

### Loss report

```python
{{#include ../../examples/recipes/loss_report.py}}
```

Prints each file's loss ledger and a plain explanation. [Quickstart](quickstart.md#3-what-was-lost) explains every
field.

### Classify N-MNIST

```python
{{#include ../../examples/recipes/classify_nmnist.py}}
```

```text
N-MNIST test accuracy 0.9907 (60000 train, 10000 test samples)
```

### Detect road users on eTraM

```python
{{#include ../../examples/recipes/detect_etram.py}}
```

```text
eTraM val mAP 0.2779  mAP50 0.6805  (32 val windows)
```

A detector trained on eTraM (`etram_detector_r34.pt`, given with the data) scored on one eTraM validation recording,
20 s on 4 CPU cores. [Quickstart step 5](quickstart.md#5-detect-objects-on-etram) says how the file was made.

### Train a detector on eTraM

```python
{{#include ../../examples/recipes/train_etram.py}}
```

```text
eTraM val mAP 0.2000  mAP50 0.4531  (12500 train, 8673 val windows)
```

6 epochs on one share of an NVIDIA H200 NVL, 24.4 min.

### Detect drones on FRED

```python
{{#include ../../examples/recipes/detect_fred.py}}
```

The same eight lines as the eTraM training recipe with the folder changed; `Detection` recognises FRED's
`<sequence>/Event/events.hdf5` and `coordinates.txt` layout.

## Representations

### Count image

```python
import event_vision_sdk as evs
ev = evs.read("sparklers.raw")
counts = evs.repr.count_image(ev)
print(counts.shape, counts.dtype, int(counts.sum()))
```

```text
(2, 480, 640) float32 521252
```

![Count image of sparklers.raw: OFF and ON events per pixel](gallery/count_image.png)

### Voxel grid

```python
vox = evs.repr.voxel_grid(ev, bins=5)
print(vox.shape, vox.dtype)
```

```text
(5, 480, 640) float32
```

![Voxel grid of sparklers.raw, bins 0, 2 and 4](gallery/voxel_grid.png)

### Time surface

```python
surface = evs.repr.time_surface(ev, geometry=ev.geometry)
print(surface.shape, surface.dtype)
```

```text
(2, 480, 640) float32
```

![Time surface of sparklers.raw](gallery/time_surface.png)

## Bridges

### PyTorch

```python
import torch
ds = evs.torch.EventDataset("sparklers.raw", window_us=10_000, transform=evs.repr.voxel(bins=5))
loader = torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=evs.torch.collate)
batch = next(iter(loader))
print(len(ds), type(batch).__name__, sorted(batch) if isinstance(batch, dict) else len(batch))
```

```text
10 dict ['data', 'event_count', 'index', 'ledger', 'ledger_complete', 'ledger_scope', 'source', 'window_index', 'window_start', 'window_stop', 'window_unit']
```

### Lightning

```python
import lightning as L

class Tiny(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
    def training_step(self, batch, i):
        return (self.w - 1).pow(2).sum()
    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

dm = evs.lightning.EventDataModule("sparklers.raw", window_us=10_000, batch_size=4)
L.Trainer(max_epochs=1, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False).fit(Tiny(), datamodule=dm)
```

Trains one epoch on the CPU and prints nothing.

### Hugging Face datasets

```python
hf = evs.hf.to_dataset("sparklers.raw", window_us=10_000)
print(hf)
print(len(evs.hf.window(hf, 0)))
```

```text
Dataset({
    features: ['x', 'y', 'p', 't', 'window_start', 'window_stop', 'event_count'],
    num_rows: 10
})
83235
```

### Arrow

```python
table = evs.arrow.to_arrow(evs.read("sparklers.raw"))
print(table.num_rows, table.schema.names)
print(len(evs.arrow.from_arrow(table)))
```

```text
521252 ['x', 'y', 'p', 't']
521252
```

### Tonic

```python
import tonic.transforms as T
digit = evs.read("00004.bin", format="nmnist")
frames = evs.tonic.Apply(T.ToFrame(sensor_size=evs.tonic.sensor_size(digit), n_time_bins=3))(digit)
print(frames.shape, frames.dtype)
```

```text
(3, 2, 34, 34) int16
```

![Three Tonic frames of an N-MNIST digit, ON minus OFF](gallery/tonic_frames.png)

### OpenEB

```python
from event_vision_sdk.openeb import EventsIterator
sizes = [len(evs) for evs in EventsIterator("sparklers.raw", delta_t=10_000)]
print(len(sizes), sum(sizes), sizes[:3])
```

```text
10 521252 [83235, 82377, 52615]
```

### ROS 2 and MCAP

```python
evs.write("sparklers.mcap", ev, format="ros2")
back = evs.read("sparklers.mcap")
print(len(back), (back.x == ev.x).all())
```

```text
521252 True
```
