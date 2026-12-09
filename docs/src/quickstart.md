# Quickstart

From `pip install` to a trained detector in five short steps. Each script is a file in `examples/recipes/` of the
repository, shown here exactly as it is and executed by the docs' example runner (`docs/tools/run_examples.py`). The
results under each script are from measured runs.

| Step | Script | Lines | Measured result |
|---|---|---|---|
| 1 | Install | 2 commands | 297 s for the wheel, PyTorch and the detection extras in one pip command |
| 2 | [Read any file](#2-read-any-file) | 6 | 7 files, 6 formats, one call |
| 3 | [Loss report](#3-what-was-lost) | 8 | what each read lost, and how sure the reader is |
| 4 | [Classify N-MNIST](#4-classify-n-mnist) | 6 | 99.00% test accuracy, 56 s |
| 5 | [Detect objects on eTraM](#5-detect-objects-on-etram) | 6 | val mAP 0.278, mAP50 0.681, 20 s on 4 CPU cores |

Step 4 and the training recipe in step 5 ran on one share of an NVIDIA H200 NVL capped at 44,397 MiB. Install times are a fresh virtual
environment with pip's cache turned off.

## 1. Install

The Event Vision SDK installs from its wheel; the Python package is imported as `event_vision_sdk`. Steps 2 and 3 need only
the wheel. Steps 4 and 5 add PyTorch, and the detector adds the COCO metric packages:

```bash
python -m venv ev && . ev/bin/activate
pip install event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_x86_64.whl torch torchvision torchmetrics pycocotools
```

On Linux, plain `pip install torch` fetches the CUDA build, which brings NVIDIA's GPU libraries with it: the
environment above took 5.4 GB of disk. On a machine without an NVIDIA GPU, install the CPU build from PyTorch's own
index instead. The same environment then took 0.95 GB (953,080,654 bytes measured):

```bash
pip install event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_x86_64.whl
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install torchmetrics pycocotools
```

Everything below runs on a CPU, only slower. Step 4 writes a 2.1 GB tensor cache for N-MNIST. The detector in step 5
trains straight from the raw recordings and writes nothing; [step 5](#train-your-own-detector) says how to opt into a cache.

[Installing the Python package](guides/python-install.md) covers building the wheel from source.

### Bundled sample recording

Every wheel ships with a built-in EVT3 recording (`openevent.sample_evt3_path()`) and the repository includes a 96 KiB
GenX320 slice (`crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw`), so steps 2 and 3 run immediately with
no external download:

```bash
python -c "import openevent as oe; print(oe.sample_evt3_path())"
python examples/recipes/read_any.py crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
python examples/recipes/loss_report.py crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

```text
EVT21  320x320        11,269 events  t 0..16219  clean_except_declared=False  crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

For steps 4 and 5, download the official publisher archives for N-MNIST (the loader verifies each zip's MD5 against the
registry, so truncated subsets are refused) and eTraM.

## 2. Read any file

`openevent.open` (or `event_vision_sdk.open`) settles the format and the sensor size, and `read()` returns every event with its loss ledger.

```python
{{#include ../../examples/recipes/read_any.py}}
```

On seven files (`python read_any.py <files>`):

```text
EVT2   640x480       521,252 events  t 0..95871  clean_except_declared=True  sparklers.raw
EVT3   1280x720    39,297,796 events  t 7800..30057864  clean_except_declared=False  pedestrians.raw
DAT    640x480     4,588,809 events  t 54..6284062  clean_except_declared=False  rec_i.dat
AEDAT4 640x480       521,252 events  t 0..95871  clean_except_declared=True  sparklers_LZ4.aedat4
HDF5   640x480       521,252 events  t 0..95871  clean_except_declared=True  sparklers.hdf5
HDF5   1280x720    10,841,820 events  t 8176..110265518  clean_except_declared=True  fred/seq/12/Event/events.hdf5
ATIS40 34x34          5,293 events  t 581..308529  clean_except_declared=False  n-mnist/Test/0/00004.bin
```

`rec_i.dat` is OpenEB's `80_balls.raw` sample saved as a DAT file: the same 4,588,809 events with the same
timestamps (the two files differ in the polarity of one event). If you have `80_balls.raw`, reading it prints
`EVT2   640x480     4,588,809 events  t 54..6284062  clean_except_declared=False  80_balls.raw`: no event is
known lost, and the ledger reports the file as unproven rather than clean.

The last flag is `clean_except_declared`, explained in the next step. The EVT 3.0 file is not clean
because its stream ends mid-packet and its clock runs backwards twice; the reader keeps every event it can decode and
records both in the ledger.

## 3. What was lost

Every read keeps a loss ledger: one record per place where the reader could not account for every byte. This recipe
prints it for each file.

```python
{{#include ../../examples/recipes/loss_report.py}}
```

On an intact RAW file:

```text
sparklers.raw
  clean=False clean_except_declared=True events_lost=Interval(at least 0)
   {'stage': 'Io', 'cause': 'Unknown', 'events_lo': 0, 'events_hi': None, 'words': 0, 'bytes': 0}
   EVT2, 521,252 events delivered. no damage found. Clean except declared: nothing was lost beyond what the source declares (a RAW file's physical end does not prove the acquisition ended).
```

The last line of each file comes from `openevent.diagnose(path).receipt["explain"]`: one plain sentence saying how many
events were delivered and what, if anything, was lost. `openevent.diagnose(path)` reads the file once more and returns a
receipt; besides `"explain"` it holds the full `"ledger"`, the `"inputs"` and `"outputs"`, and `"status"`. Start
there when a file looks wrong.

**In short: "at least 0" means "unknown", not "zero".** `events_lost=Interval(at least 0)` says that no loss was
found, but that the file cannot prove nothing is missing. Only `Interval(exactly 0)` is a proof of zero loss.

Why an intact RAW file is not "proven complete": a RAW file is a bare stream of event words with no record of how
many events the camera sent or where the recording was meant to end. If the camera or the disk stopped early, the
file would look exactly the same, a clean stream that just ends. So the reader reports what it can prove (every byte
it saw decoded, no damage) and records the end of the file as "at least 0 events lost". An AEDAT 4 file can do
better, because its container records its own end; there the reader can write `exactly 0`.

How to read it:

- **Each ledger row** is one record: the stage that saw it (`Io` reading bytes, `Decode` turning bytes into events),
  the cause, and bounds on the events lost (`events_lo` to `events_hi`; `None` means no upper bound is known).
- **`clean`** is true only when the ledger has no record at all. An intact RAW or DAT file reads `clean=False` on
  purpose: a file cannot prove its own completeness. The camera may have produced events after the last byte was
  written, so the reader records the end of the file as `Io / Unknown`, "at least 0 events" lost.
- **`clean_except_declared`** is true when every record is one the reader declares and bounds itself. A RAW reader
  that read to the physical end declares that end-of-file record, so an intact RAW file is clean except declared.
  The DAT reader declares nothing, so an intact DAT file never is.
- **`events_lost`** is the total as an interval. `Interval(exactly 0)` is a proof that nothing was lost (an intact
  AEDAT 4 file, whose container records its own end); `Interval(at least 0)` means nothing is known to be lost, but
  completeness is not proven.

To try a damaged file yourself, cut an AEDAT 4 file short with one line. The numbers here come from an LZ4-compressed
AEDAT 4 file of the 80 balls recording (32,786,554 bytes), cut after its first 18,032,607 bytes:

```bash
head -c 18032607 80_balls_LZ4.aedat4 > balls_trunc.aedat4
python loss_report.py balls_trunc.aedat4
```

On damaged files the explanation names the damage: that truncated AEDAT 4 file reports that "61,552 bytes after it
were not decoded" and keeps every event before the damage (2,520,000 delivered); a RAW file with two stray bytes at its end reports
"bytes at the end that never complete an event word". [Loss ledger](concepts/loss-ledger.md) and
[Completion](concepts/completion.md#clean-except-declared) define every term.

## 4. Classify N-MNIST

`openevent.datasets.NMNIST` reads the publisher's `train.zip` and `test.zip`, builds count-image tensors once and caches
them; `openevent.models.fit` trains with mixed precision on the GPU when there is one.

```python
{{#include ../../examples/recipes/classify_nmnist.py}}
```

```text
epoch 1/5: loss 0.3234, 6s
epoch 5/5: loss 0.0041, 25s
N-MNIST test accuracy 0.9900 (60000 train, 10000 test samples)
```

Run time 56 s, including unpacking both zips and building the tensors. `root` is the folder that holds a folder
named exactly `n-mnist` with the two zip files in it, as the publisher ships them (the SDK unpacks them itself):

```text
<root>/n-mnist/train.zip
<root>/n-mnist/test.zip
```

A folder with another name, such as `NMNIST`, is not found, and the error then names this layout.

Train and test are two separate dataset objects, one per `split`.
`train.in_channels` is 2 (OFF and ON counts on a 34 x 34 grid); pass it to the model rather than a number.
`small=True` suits inputs this small. Before the first epoch `fit` prints the device it trains on, for example
`fit: 60000 samples on cpu (cpu), 8 loader workers, amp=False`; check it if you expected a GPU. The first run writes
2.1 GB to the tensor cache: 1.46 GB of unpacked files and 0.65 GB of tensors.

## 5. Detect objects on eTraM

The first try scores a pre-trained detector on an eTraM validation slice, so it needs no GPU and no training time.
Place a validation folder (for example `etram_small/`) holding a trained checkpoint and a labelled recording, and run
the recipe from the parent folder (or put its full path in `root`):

- `etram_detector_r34.pt`, a trained `openevent.models.detector` (117,204,332 bytes, SHA-256
  `8426091ee3a939023818d480ab3de16494caa63212bed403b48b66ba38d112dc`);
- `val/val_night_011.raw` with `val/val_night_011_bbox.npy`, one eTraM validation recording and its boxes.

```python
{{#include ../../examples/recipes/detect_etram.py}}
```

```text
eTraM val mAP 0.2779  mAP50 0.6805  (32 val windows)
```

Measured 2026-10-30 as a newcomer runs it: a fresh virtual environment with the CPU build of PyTorch (step 1), the
script above unchanged, 4 CPU cores, no GPU. It took 20 s. Per class, pedestrian scored 0.362 and vehicle 0.194; this
night recording holds no micro-mobility box.

How `etram_detector_r34.pt` was made: `openevent.models.detector(3, 20)` (ResNet-34 FCOS from ImageNet weights) trained
with `openevent.models.fit(model, train, epochs=1, batch_size=32)` on all 20 recordings of the eTraM train folder
(`downsample=2`, `every=10`, 6,253 windows), then saved with `torch.save(model.state_dict(), path)`. One epoch took
114 min on 24 CPU cores; final loss 1.5877. `val_night_011` is a validation recording, so the detector never saw it.

eTraM labels traffic from a fixed camera in three classes: 0 pedestrian, 1 vehicle, 2 micro-mobility (the eTraM
README; its eight-class labels put car, bus, truck and tram in class 1, bicycle and motorbike in class 2).

`openevent.datasets.Detection(root)` pairs each recording in `root` with its boxes, cuts a 50 ms window ending at each
labelled time, and turns each window into a tensor the detector can take.

- **`root` is the folder that directly holds the labelled recordings**: `<name>.raw` (or `.dat`, `_td.dat`, `_td.h5`)
  beside `<name>_bbox.npy`, or FRED's `<sequence>/Event/events.hdf5` with `<sequence>/coordinates.txt`. It does not
  look in subfolders. eTraM ships `train/` and `val/` folders; pass one of them. If you pass the parent folder, the
  error names the subfolders to use.
- **`split`** does not choose files; the folder does. It only changes the box filter: `"train"` (the default) also
  drops boxes wider than 90% of the sensor, `"val"` keeps them. Pass `split="val"` for the set you evaluate on.
- **`num_classes`** is read from the data: the highest class number in that folder, plus one. `val_night_011` alone
  reads 2, so the recipe passes eTraM's `num_classes=3`. The checkpoint holds 3 classes and refuses any other number.
- **Channels**: each window is split into `bins=10` time slices, and each slice has an OFF and an ON channel, so a
  sample has 2 x 10 = **20 channels**. Pass `val.in_channels` to the model, never a number of your own.
- `downsample=2` halves the resolution (1280 x 720 becomes 640 x 360, boxes too); `every=10` keeps every tenth labelled
  time. The checkpoint was trained at `downsample=2`; keep it.

`weights=` loads a saved state dict and skips the ImageNet download. `result` is a dictionary of 14 numbers.
**`result["map"]` is the mAP** (COCO, averaged over overlap thresholds 0.50 to 0.95); `result["map_50"]` is mAP at
overlap 0.50. A value of `-1` means "no data", for example no object in that size range, and is not a score.
[`event_vision_sdk.metrics`](reference/python/event_vision_sdk.metrics.md) lists every key.

A detector trained on another set also runs here: `openevent.models.rvt(ckpt, dataset="1mpx", labels={"pedestrian": 0,
"car": 1, "two-wheeler": 2})` scores the official RVT-B Prophesee 1 Mpx checkpoint with RVT's classes renumbered to
eTraM's, and `openevent.metrics.detection_map` takes it the same way. On the same recording it scored mAP 0.1244, mAP50
0.2360 in 18 s on 4 CPU cores, below the eTraM-trained detector above.

### Train your own detector

[`examples/recipes/train_etram.py`](gallery.md#train-a-detector-on-etram) trains `openevent.models.detector` on the full
eTraM train folder and scores it on the full val folder:

```python
{{#include ../../examples/recipes/train_etram.py}}
```

`openevent.models.detector` starts its backbone from ImageNet weights (`pretrained=True`, the setting behind the numbers
below). The first call downloads them from `download.pytorch.org` into `~/.cache/torch/hub/checkpoints`: 87 MB for the
default `resnet34`, once. Pass `pretrained=False` to skip the download and start from random weights.

The detector trains straight from the recordings: each window is built from the raw file when the loader asks for it,
and nothing is written to disk. A training epoch reads each recording once, front to back, and the order changes every
epoch: each loader worker takes whole recordings, interleaves windows from them, and mixes them in a pool of
`shuffle_buffer=64` windows. On eTraM (`downsample=2`, `every=5`, 8 workers) the loader delivered 12,352 windows in
13.5 to 99.6 s per epoch on a shared CPU box, faster than the GPU trains on them.

To trade disk for speed on later epochs, pass `cache=True` (or a folder). The first run then writes every window
as a tensor: 2 x `bins` x height x width bytes each, 4,608,000 bytes at `downsample=2`, so 97.6 GB for this recipe.
Later epochs read those files instead of decoding. That only pays when the 97.6 GB stays in memory; otherwise
reading it back is slower than decoding the 17.7 GB of raw recordings. The cache folder defaults to
`~/.cache/event-vision-sdk/tensors` (or `EVENT_VISION_SDK_CACHE`), is reused when the files and settings match, and is never
deleted for you.

The run below was measured with `cache=True` on one share of an NVIDIA H200 NVL; the streamed windows are equal cell
for cell.

```text
epoch 6/6: loss 0.7304, 1057s
eTraM val mAP 0.2000  mAP50 0.4531  (12500 train, 8673 val windows)
```

eTraM v1.1 static RAW files (1280 x 720, 20 train and 25 val recordings with labels, 3 classes present), 6 epochs.
Run time 24.4 min on the GPU. On a CPU training is not a first try: one epoch from ImageNet weights on two recordings
(1,193 windows) took 10.5 min on 4 cores and scored mAP 0.0000. Budget about 0.5 s x (training windows x `epochs` +
validation windows) on 4 cores with `downsample=2`. The same recipe trains on FRED with only the folder
changed: [`examples/recipes/detect_fred.py`](gallery.md#detect-drones-on-fred).

## Next

- [Gallery](gallery.md): every recipe and bridge as a snippet, with what it prints.
- [Bridges](guides/python-bridges.md): PyTorch, Lightning, Hugging Face, Arrow, Tonic, OpenEB and ROS 2.
- [Python API reference](reference/python/index.md): every public name.
- [Open and show any source](guides/python-open-show.md): cameras, replays and notebooks. `openevent.show` renders Studio's polarity picture; its frames equal Studio's when the frame rate, window and
  rendering settings match and Studio's noise filter is set to `all`.
