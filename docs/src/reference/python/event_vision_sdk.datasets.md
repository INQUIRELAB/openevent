# `event_vision_sdk.datasets`

Ready-made PyTorch datasets for training. Each one reads the publisher's files, builds every sample tensor once,
stores the tensors in a cache folder, and memory-maps them on later runs. `NMNIST` and `Detection` need PyTorch;
`fetch` and `names` do not.

## Which folder to pass as `root`

`Detection(root)` looks only at the files directly inside `root`. It does not search subfolders, so a dataset that
ships `train/` and `val/` folders is two datasets, one per folder:

```text
etram/
  train/   train_day_0001.raw  train_day_0001_bbox.npy  ...   ->  Detection("etram/train")
  val/     val_night_011.raw   val_night_011_bbox.npy   ...   ->  Detection("etram/val", split="val", num_classes=...)
```

Two layouts are recognised:

- **Prophesee** (eTraM, Gen1, 1 Mpx): each `<name>_bbox.npy` sits beside its recording `<name>.raw`, `<name>.dat`,
  `<name>_td.dat`, `<name>_td.h5`, `<name>.h5` or `<name>.hdf5`. The box file is the Prophesee NumPy table with fields
  `t, x, y, w, h, class_id` (others are ignored). A box file with no recording beside it is listed in `.skipped`.
- **FRED**: `root/<sequence>/Event/events.hdf5` with `root/<sequence>/coordinates.txt`. All boxes are class 0.

If `root` holds neither, the error names the subfolders that do (for example
`labelled recordings are in subfolders ['train', 'val']: pass one of them as root`).

`NMNIST(root)` wants the folder that holds `n-mnist/train.zip` and `n-mnist/test.zip`, the publisher's zips as
downloaded. With `download=True` and no zip present, it downloads it.

## `Detection` parameters

| Parameter | Default | What it does |
|---|---|---|
| `root` | required | folder that directly holds the labelled recordings (above) |
| `split` | `"train"` | changes only the box filter. With `"train"`, boxes wider than 90% of the sensor are dropped as well. Any other value (use `"val"` or `"test"`) keeps them. It does not pick files: the folder does |
| `window_us` | `50_000` | length of the event window that ends at each labelled time, in microseconds |
| `bins` | `10` | time slices per window. Each slice has one OFF and one ON channel, so a sample has **2 x `bins` channels** (20 by default) |
| `preset` | `"rvt"` | histogram rule. `"rvt"` is RVT's stacked histogram: event counts per pixel, per slice and polarity, capped at 10, stored as `uint8`. `"rvt_2024"` follows the later RVT code in three edge details (window end included, timestamps made non-decreasing, count overflow) |
| `downsample` | `1` | integer factor that divides the sensor size and the boxes. `2` turns 1280 x 720 into 640 x 360 |
| `every` | `1` | keep every n-th labelled time. `every=5` keeps one window in five: five times fewer samples and a five times smaller cache |
| `filter` | `"rvt"` | box clean-up before training. `"rvt"` clips boxes to the sensor and drops empty ones, boxes under 5 x 5 pixels (sensors 640 pixels wide or more), or for smaller sensors boxes under 10 pixels on a side or with a diagonal under 30. `None` keeps every box. A labelled time whose boxes are all dropped is skipped |
| `num_classes` | `None` | number of classes. `None` takes the highest `class_id` found in **this** folder plus one. Pass `num_classes=train.num_classes` to the validation set so both agree: a validation folder may lack the highest class (eTraM's `val_night_011` alone reads `num_classes=2`) |
| `cache` | `None` | cache folder for this dataset (see below) |
| `open_kwargs` | `None` | dictionary passed to `event_vision_sdk.open` for each recording |

Each sample is `(x, target)`. `x` is a `uint8` tensor of shape `(2 * bins, height, width)` after downsampling:
channels `0 .. bins-1` are OFF events, `bins .. 2*bins-1` are ON events, oldest slice first. `target` is a
dictionary with `boxes` (`float32`, shape `(n, 4)`, corners `x1, y1, x2, y2` in downsampled pixels) and `labels`
(`int64`, shape `(n,)`), the format torchvision detectors take.

Attributes you pass on to the model: `in_channels` (2 x `bins`) and `num_classes`. Also `geometry` (width, height
after downsampling), `recordings`, `skipped` and `layout` (`"prophesee"` or `"fred"`).

## `NMNIST` parameters

| Parameter | Default | What it does |
|---|---|---|
| `root` | `None` | folder holding `n-mnist/train.zip` and `n-mnist/test.zip`; `None` uses `~/.cache/event-vision-sdk/datasets` |
| `split` | `"train"` | `"train"` (60,000 samples) or `"test"` (10,000). Train and test are two separate objects |
| `download` | `False` | download the zip when it is missing |
| `representation` | `None` | a `event_vision_sdk.represent` kind, or a `event_vision_sdk.repr` object such as `openevent.repr.voxel_grid(bins=5)`; `None` is `"count_image"` |
| `transform` | `None` | a function of the sample's `Events`, called on every access instead of a representation; nothing is cached. `openevent.tonic.to_tonic` gives Tonic's structured arrays |
| `cache` | `None` | cache folder (see below) |
| `**params` | | keyword options of the representation, for example `polarity="merged"` |

Each sample is `(x, label)`: a `float32` tensor (or what `transform` returns) and an `int` from 0 to 9. With the default count image, `x` has shape
`(2, 34, 34)`: OFF and ON counts. Pass `train.in_channels` to the model rather than a number.

## The tensor cache

Building tensors is the slow step, so each dataset writes them once and reuses them.

- **Where**: the `cache=` argument, else the folder in the environment variable `EVENT_VISION_SDK_CACHE`, else
  `~/.cache/event-vision-sdk/tensors`. Set `EVENT_VISION_SDK_CACHE=/big/disk/ue-cache` before a large run.
- **When it is rebuilt**: the file name carries a key made from the recording's path, size and modification time and
  from every parameter that changes the tensor. Changing `bins`, `downsample`, `every` or `window_us` writes a new file
  and leaves the old one in place. Nothing is deleted for you; delete the folder to free the space.
- **Size of a `Detection` window**: 2 x `bins` x height x width bytes after downsampling. For eTraM (1280 x 720) with
  `bins=10`: 18,432,000 bytes at `downsample=1`, 4,608,000 bytes at `downsample=2`, 1,152,000 bytes at `downsample=4`.
  The quickstart's eTraM recipe builds 21,173 windows (12,500 train, 8,673 val) and writes 97.6 GB (97,565,193,728
  bytes measured). A small run of 1,000 windows at `downsample=2` takes 4.6 GB.
- **Size of N-MNIST**: 2.1 GB in all (2,110,875,470 bytes measured): 1.46 GB of unpacked `.bin` files, then 555 MB of
  train tensors and 92 MB of test tensors (9,248 bytes per sample).
- **How to make it smaller**: raise `every` (fewer windows), raise `downsample` (4 times smaller per step of 2), lower
  `bins`, or point `cache=` at a disk with room.

## `fetch` and `names`

`names()` lists the datasets `fetch` knows. `fetch(dataset, split="test", root=None, download=False)` returns
`{"path", "sha256", "downloaded"}` for the publisher's file of that split. With
`download=False` and the file missing, it raises instead of downloading.

## Signatures

Generated by `docs/tools/api_ref.py` from the installed package: signatures from the `.pyi` stubs where they exist, otherwise from `inspect.signature`, and the text each object carries. A name with no text lists its signature only. The text above this section is hand-written in `docs/api_intro/event_vision_sdk.datasets.md` and kept when the page is regenerated.

## `Detection`

<!-- no-run: signature listing, not code -->
```python
class event_vision_sdk.datasets.Detection(root: _Path, *, split: str='train', window_us: int=50000, bins: int=10, preset: str='rvt', downsample: int=1, every: int=1, filter: Optional[str]='rvt', num_classes: Optional[int]=None, cache: Union[bool, _Path, None]=None, open_kwargs: Optional[Mapping[str, Any]]=None, shuffle: Optional[bool]=None, shuffle_buffer: int=64) -> None
```

## `NMNIST`

<!-- no-run: signature listing, not code -->
```python
class event_vision_sdk.datasets.NMNIST(root: Optional[_Path]=None, split: str='train', download: bool=False, representation: Union[str, Representation, None]=None, *, transform: Optional[Callable[[Events], Any]]=None, cache: Optional[_Path]=None, **params: Any) -> None
```

Members:

- `NMNIST.geometry`
- `NMNIST.num_classes`

## `fetch`

<!-- no-run: signature listing, not code -->
```python
event_vision_sdk.datasets.fetch(dataset: str, split: str='test', root: str | os.PathLike[str] | None=None, *, download: bool=False) -> dict[str, Any]
```

## `names`

<!-- no-run: signature listing, not code -->
```python
event_vision_sdk.datasets.names() -> list[str]
```
