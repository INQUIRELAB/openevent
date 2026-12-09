# Dataset files

Python uses `import event_vision_sdk as evs`; every call returns the existing `Recording`. Append `.read()` for all events, or `.stream(n_events=100_000)` for count slices.

| Format | Open call |
|---|---|
| EVT2 / EVT2.1 / EVT3 | `evs.open("recording.raw")` |
| DAT | `evs.open("recording.dat")` |
| AEDAT4 | `evs.open("recording.aedat4", stream="events")` |
| HDF5 / Prophesee ECF | `evs.open("recording.hdf5")` |
| MCAP / Event Vision SDK archive | `evs.open("recording.mcap")` |
| AEDAT 2.0 | `evs.open("recording.aedat", chip="dvs128")` |
| AEDAT 3.1 | `evs.open("user10_fluorescent.aedat")` |
| N-MNIST / ATIS 40-bit | `evs.open("sample.bin", format="nmnist")` |
| N-Caltech101 / ATIS 40-bit | `evs.open("sample.bin", format="ncaltech101")` |
| ATIS 40-bit / caller geometry (including N-CARS distributions in this encoding) | `evs.open("sample.bin", format="atis", geometry=(120,100))` |
| HDF5 / DSEC | `evs.open("events.h5")` |
| HDF5 / MVSEC | `evs.open("sequence_data.hdf5", stream="davis/left/events")` |
| HDF5 / M3ED | `evs.open("sequence_data.h5", stream="prophesee/left")` |
| HDF5 / Gen1, 1Mpx and RVT event lists | `evs.open("sequence.h5", geometry=(304,240))` |
| NumPy / structured x,y,t,p | `evs.open("events.npy", geometry=(640,480))` |
| NumPy / plain Nx4 | `evs.open("events.npy", geometry=(640,480), columns="xytp")` |
| NumPy / NPZ selected array | `evs.open("events.npz", geometry=(640,480), stream="events")` |
| ROS1 / bag v2 | `evs.open("events.bag", stream="/dvs/events")` |
| ROS2 / MCAP EventArray | `evs.open("events.mcap", stream="/events")` |
| ROS2 / SQLite db3 EventArray | `evs.open("events.db3", stream="/events")` |
| Event Stream `.es`, DVS and ATIS | `evs.open("events.es")` |
| Parquet with x, y, t, p columns, flat or lists per row | `evs.open("events.parquet", geometry=(240, 180))` |

Rust dataset files use the same checked opener and `EventBatch` columns:

```rust,ignore
use unievent_datasets::{open, Options};
let r = open("sample.bin", Options {
    format: Some("nmnist".into()), ..Options::default()
})?;
let (events, ledger) = r.read_all();
```

`Options` also accepts `geometry`, `chip`, `columns`, `stream`, `convention`, `time_unit` (`us`, `ns`, `s`) and `timestamp_unit` (`us`, `ns`). Existing Rust format-specific readers remain available. Dataset event lists are decoded eagerly; Python count slicing uses the existing stream interface after decoding the stored list.

Coordinates retain their stored values, except for AEDAT2 DVS128 (see below). RVT-style HDF5 column lists normalize signed -1/+1 polarity to 0/1 and annotate that mapping; binary polarity is unchanged. Mixed -1/0 coding and other polarity values refuse. No transpose, polarity inversion, timestamp clamping or sorting is applied. Decreasing timestamps are delivered and counted in the loss ledger. Dataset geometry conventions and caller geometry are recorded there as named annotations. A complete file still cannot establish whether capture lost events before writing; the ledger keeps that uncertainty.

ATIS `.bin` has no magic: a format hint is mandatory. N-MNIST and N-Caltech101 hints select their geometry conventions; other ATIS files require caller geometry. The y=240 overflow marker adds 8192 microseconds and is counted separately. A bare timestamp decrease is not treated as a wrap.

AEDAT2 DVS128 follows the jAER and libcaer rule by default: `x = 127 - stored x` and `p = 1 - stored polarity bit`, with `y` as stored (jAER `DVS128.java` L595-598, libcaer `dvs128.c` L694-701). `convention="raw"` returns the stored values unchanged, and `convention="jaer"` names the default. Every read records the convention in the loss-ledger note and in the header field `aedat2.convention`, and a receipt names it under `reader.convention`, so a reproduced read uses the same one. `convention` applies only to AEDAT2 DVS128 files; DAVIS, other formats and any other value are refused. `evs.datasets.read_options("reach")` returns `convention="raw"`, because the Reach authors' surface images follow the stored bits. Tonic 1.6.0 `read_dvs_128` swaps the axes and keeps the stored polarity, so it matches neither convention.

AEDAT2 must declare DVS128/DAVIS in its header or receive `chip`. DAVIS also needs geometry. AEDAT2 refuses ambiguous `#` header candidates, including short final suffixes and bytes that could form a DAVIS event within caller geometry, instead of guessing where binary data begins. AEDAT3 requires RAW packets and a declared source. These readers accept polarity event lists; unknown, non-polarity or invalidated AEDAT records cause an error instead of disappearing.

HDF5 identifies layouts from datasets, never the filename. DSEC adds `t_offset` and requires `ms_to_idx`; whole-file reads traverse all event columns without using that index. MVSEC stores Nx4 x,y,t(seconds),p; M3ED uses `/prophesee/{left,right}` with calibration resolution. Gen1/1Mpx/RVT event columns use `/events/{x,y,t,p}` plus optional width/height. Compound event lists require exactly x,y,t,p. Representation tensors are not event lists: the error names found paths. Multiple event streams require `stream`.

The ECF reader retains its existing implementation. Other HDF5 layouts need libhdf5 (`EVENT_VISION_SDK_HDF5_LIBRARY` can name its full path); unavailable compression plugins cause a named read error. ROS2 db3 needs sqlite3 (`EVENT_VISION_SDK_SQLITE_LIBRARY` can name it). Each db3 read calls `sqlite3_initialize`; repeated calls do nothing while that library stays initialized. On Windows, a library named by absolute path loads its own dependencies from its directory first, as `ctypes` does, so that directory is trusted as much as the library itself; a bare name uses the standard search order. ROS1 bag chunks support none, LZ4 and bz2; bz2 needs libbz2. No OpenEB library is used.

NumPy supports NPY v1/v2/v3, integer/bool and exactly representable floating scalars, either byte order, structured arrays and C/Fortran Nx4 arrays. Structured arrays require scalar x,y,t,p fields; objects, nested types and extra semantic fields are refused. Plain arrays require `columns`; multiple NPZ arrays require `stream`. NumPy timestamps default to microseconds; another unit requires `time_unit`.

ROS accepts `dvs_msgs/EventArray` (ROS1 serialization) and `dvs_msgs/msg/EventArray` (ROS2 CDR) in physical message order. Geometry comes from each message. Non-event messages remain container metadata. Selecting one of several event topics records the exact excluded event count. A timestamp requiring finer precision than integer microseconds is refused by default. `timestamp_unit="ns"` (Python `evs.open(path, timestamp_unit="ns")`) returns exact integer nanoseconds. ROS1 bags, MCAP, db3 and MVSEC HDF5 accept it; every other reader refuses it. The header then says `dataset.time_unit: ns`, and `Recording.time_unit`, `EventStream.time_unit` and `Events.time_unit` say `"ns"`. `stream(delta_t=..., start_ts=...)` and the PyTorch `window_us` stay microseconds and are scaled by 1000, so window bounds come back in nanoseconds. Filters, file and archive writers and time surfaces take microseconds and refuse nanosecond events. Such a recording yields `Events` from `stream()` in both layouts, so the unit travels with every slice.

The following gate examples use small specification-built files under the OS temporary directory. They demonstrate the opener; they are not real-dataset validation evidence.

```text
aedat2: 1 events; columns x/y/p/t; loss ledger retained
```

```text
aedat3: 1 events; columns x/y/p/t; loss ledger retained
```

```text
atis: 1 events; columns x/y/p/t; loss ledger retained
```

```text
dsec: 2 events; columns x/y/p/t; loss ledger retained
```

```text
mvsec: 2 events; columns x/y/p/t; loss ledger retained
```

```text
m3ed: 2 events; columns x/y/p/t; loss ledger retained
```

```text
rvt: 2 events; columns x/y/p/t; loss ledger retained
```

```text
npy: 1 events; columns x/y/p/t; loss ledger retained
```

```text
npz: 1 events; columns x/y/p/t; loss ledger retained
```

```text
rosbag: 1 events; columns x/y/p/t; loss ledger retained
```

```text
mcap: 1 events; columns x/y/p/t; loss ledger retained
```

```text
db3: 1 events; columns x/y/p/t; loss ledger retained
```
