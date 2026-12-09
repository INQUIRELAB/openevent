# Format registry and plug-ins

Every reader and writer is an entry in one registry, keyed by name, aliases,
magic bytes and file extensions. `event_vision_sdk.open`, the CLI and Studio's file
mode all detect and decode through it, and `event-vision-sdk convert` and
`event_vision_sdk.write` write through it. `event-vision-sdk formats` (CLI) and
`event_vision_sdk.formats()` (Python) list every entry.

## Detection order

1. A named format (`--format`, `format=`) decides. A built-in name keeps its
   content checks (a named `evt3` on an EVT 2.1 file is refused).
2. The built-in content probes run in their fixed order: dataset containers,
   AEDAT4, HDF5/ECF, MCAP, Arrow, then the RAW and DAT header heuristics.
3. Plug-in readers are matched by their magic bytes, read as far as the
   longest registered magic.
4. Registered readers are matched by extension, then `.dat`, then headerless
   RAW. A pinned `/proc/self/fd/N` or `/dev/fd/N` path is matched by the name
   of the file it points to.

Built-in detection always wins. A registered name or alias never replaces a
built-in or an earlier entry, and a plug-in may not claim a magic that starts
with `%` or `#`, a DAT record start (`00`, `0C` or `0E` then `08`), or any
prefix or extension of a built-in magic, nor an extension a built-in reader or
writer uses: the registration is refused.

## Writers

| Name | Extensions | Keeps `converted_from` and `input_loss_ledger` | Read back by |
|---|---|---|---|
| `evt2`, `evt21`, `evt3` | none (`.raw` needs `--to`) | RAW header lines | the RAW reader (absolute time base), OpenEB |
| `dat` | `.dat` | `%` header lines | the DAT reader, OpenEB |
| `aedat4` | `.aedat4` | attributes of an `event-vision-sdk` node inside stream 0 of the info XML | the AEDAT4 reader, dv-processing, `aedat` |
| `hdf5` | `.h5`, `.hdf5` | `event_vision_sdk/header`, JSON bytes | the dataset HDF5 reader (`events/x,y,t,p`, `width`, `height`), h5py |
| `npy` | `.npy` | no room: a lossy input is refused | the NumPy reader with `geometry`, NumPy |
| `npz` | `.npz` | `event_vision_sdk_header.npy`, JSON bytes | the NumPy reader (picks `events.npy`, reads `geometry.npy`), NumPy |
| `csv` | `.csv`, `.txt` | `# key: value` lines | the CSV reader, pandas, NumPy |
| `arrow` | `.arrow`, `.feather`, `.ipc` | schema metadata | the Arrow reader, pyarrow, polars |

`hdf5` loads libhdf5 at run time, as the dataset HDF5 reader does
(`EVENT_VISION_SDK_HDF5_LIBRARY` names it). AEDAT4 coordinates must fit 16-bit signed
fields; DAT keeps its 14-bit and 2^32 µs limits.

Every writer refuses what it cannot hold exactly, and `convert` then exits
non-zero with no output file: DAT refuses times below 0 or from 2^32 µs,
ATIS refuses times that need more than 2^20 overflow markers, AEDAT4 refuses
a time that runs back (outside readers seek by each packet's time range), and
a ROS1 bag refuses a chunk past its 32-bit size fields. ROS1 and ROS2 message
times never run back, so outside readers that order messages by time keep the
event order; each event keeps its own time. `convert` refuses an input with
triggers or other non-CD records, which no writer holds, unless
`--allow-loss` is given; they are then counted in `input_loss_ledger`.
`event_vision_sdk.write` replaces its target only after the whole file is written.

### `input_loss_ledger`: loss upstream of the file

The value is one JSON object, readable without the SDK:

```json
{"schema": "event_vision_sdk.input_loss_chain", "version": 1, "meaning": "...",
 "hops": [{"hop": 1, "events_lost": {"lo": 0, "hi": null}, "ledger": {"schema": "event_vision_sdk.ledger", ...}}]}
```

Each hop is one conversion, oldest first. Its `ledger` is the loss ledger of
the source that hop decoded, and `events_lost` repeats that ledger's bounds
(`hi` null means unbounded). The last entry is the loss persisted when the
file was written: `Recording.own_loss_ledger`, `Events.own_loss_ledger` and
`loss_chain::own_losses` return it. The chain is not the file's own decode ledger: a
reader computes that afresh, and `Events.ledger` holds it, while
`Recording.input_loss_chain` and `Events.input_loss_chain` hold the chain, one
`Ledger` per hop. A writer given events that carry a chain appends their own
ledger as the next hop, so a second conversion keeps the first one's damage.
`event_vision_sdk.write`, `write_raw`, `write_dat` and `event-vision-sdk convert` all write
it, and a writer with no header refuses events that carry one. Events whose
ledger records nothing beyond an unproven end or a time regression, and that
carry no chain, write no `input_loss_ledger`. A value written before the chain
existed (one bare `event_vision_sdk.ledger` object) reads as one hop. A RAW file that
carries a chain reads with a Capture/Unknown witness: its capture cannot be
proven complete. `event-vision-sdk convert` and `agent.convert` convert such a file
without `--allow-loss`, keep the chain with that witness in its last entry,
and report it: the CLI exits 1 naming the witness, and the receipt is partial.

## New readers

- **CSV and text.** A header row names the columns (`t`/`ts`/`timestamp`,
  `x`, `y`, `p`/`polarity`, in any order); without one, rows are `t x y p`
  (the events.txt layout). Separators are commas or whitespace. Times are
  microseconds; `time_unit="s"`, `"ms"` or `"ns"` converts decimal text
  exactly and refuses a time finer than 1 µs. A `# event_vision_sdk.time_unit: U`
  line states the file's unit (the SDK's CSV writer writes `us`). When
  neither states it, microseconds are an assumption: the ledger records the
  anomaly `time_unit_assumed_us` with the rows read, and a file whose times
  then span over a century is refused with a message naming the unit.
  Events that share a timestamp (a burst, or a whole file at one time) are
  kept: equal times say nothing about the unit. Without `drop_columns`, any
  other header column is read past and declared in the ledger as a
  `DroppedColumn` (its name, position, rows and value bytes). With
  `drop_columns`, only the columns it names are dropped and any other
  column is refused; `drop_columns=[]` refuses every other column. Names
  match the header exactly, case included, and a name cannot hold a comma
  (the CLI's `--drop-columns` splits on commas).
  Geometry comes from a `# event_vision_sdk.geometry: WxH` line or `geometry=`.
- **Arrow IPC files** (`ARROW1`). Integer columns `t`, `x`, `y`, `p` of any
  width; nulls, dictionaries and compressed batches are refused.

## Plug-ins

From Rust, a crate implements `FormatReader` and/or `FormatWriter` and calls
`unievent_open::register_reader` / `register_writer` with a `Format`
(name, aliases, extensions, magic). `registry::deliver` checks coordinates and
polarity, counts timestamp descents and fills the loss ledger.

From Python, a reader returns the event columns with the sensor size and a format name, and a writer receives the
same columns and returns the bytes it wrote. This toy format stores a 4-byte magic, the width and height, then one
16-byte row per event:

```python
from pathlib import Path
import numpy as np
import event_vision_sdk as evs

TOY = np.dtype([("t", "<i8"), ("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("pad", "u1", 3)])

def read_toy(path):
    raw = Path(path).read_bytes()
    w, h = np.frombuffer(raw[4:8], dtype="<u2")
    rows = np.frombuffer(raw[8:], dtype=TOY)
    return {"x": rows["x"], "y": rows["y"], "p": rows["p"], "t": rows["t"], "width": int(w), "height": int(h), "format": "TOY"}

def write_toy(path, events, header):
    rows = np.zeros(len(events["t"]), dtype=TOY)
    for k in "txyp":
        rows[k] = events[k]
    Path(path).write_bytes(b"TOY1" + np.array([events["width"], events["height"]], dtype="<u2").tobytes() + rows.tobytes())
    return rows.nbytes

evs.register_format("toy", read=read_toy, write=write_toy, magic=b"TOY1", extensions=["toy"])
evs.write("sample.toy", evs.read("recording.raw"))
print(evs.open("sample.toy").format, len(evs.read("sample.toy")))
```

`read(path)` returns a mapping with integer `x`, `y`, `p`, `t` and optionally
`width`, `height`, `format` and `header`. `write(path, events, header)`
receives a dict of NumPy columns with `width` and `height`.

From any language, for the CLI and Studio without a rebuild: put a JSON
manifest in a directory listed in `EVENT_VISION_SDK_FORMAT_PATH`. Manifest plug-ins
run outside commands, so they are off until that variable names their
directory: nothing is picked up from the current directory or beside a data
file. Each entry must be an absolute path, and a directory or manifest that
another user owns or can change is ignored with a message on stderr.

A manifest is read only when it, its directory and every parent directory belong to the caller or root and are
not writable by group or other users (a sticky directory such as `/tmp` is accepted). The manifest is checked and
read through one open file handle. On Windows the owner and the access control list are checked.

On Windows, access entries are read in order, as Windows does: a deny entry for an account, or for Everyone,
blocks the rights it names in a later allow entry for that account. A deny entry for any other group is not counted,
because group membership can differ between sign-ins and between machines; an allow behind it is refused, and the
message says so. This can refuse a directory that Windows would protect; grant the plug-in directory to the owning
account only. The check reads no account database. A write grant to an app-container capability (a SID
starting `S-1-15-3-`) is refused like a grant to any other account. Delete rights on a parent directory are refused,
because they let that account rename the directory and put another in its place.

On Windows, a plug-in directory reaches commands as a plain path (`C:\...` or `\\server\share\...`). A command gets
the `\\?\` form instead when a path it builds from `{dir}`, or its relative program path, is too long once `{path}`
is filled in and the path is normalized as Windows does (`.` and `..` resolved). The count is in UTF-16 units with
the terminator: more than 260 for the program or an existing file, more than 248 for any other path, since a
directory is created only when an 8.3 name still fits after it. A `/` written after `{dir}` is passed as `\`. The directory
stays open without delete sharing from its check until the process exits, because the registry that holds its
commands lives that long, so neither it nor a parent directory can be renamed or deleted while the program runs. A command starts only when the directory it is given has the 128-bit
file id and volume serial number of the directory that was checked. A directory on a file system that does not report
a 128-bit file id is refused. Before each command, every path it builds from `{dir}`, and a relative program path,
is followed from the checked directory one component at a time. The command is refused when the path leaves that
directory, passes through a symbolic link, junction or mount point, reaches another volume, or names a file or
folder that another user can change or add to.

```json
{"name": "toy", "extensions": ["toy"], "magic_hex": ["544f5931"],
 "read": ["python3", "{dir}/toy.py", "read", "{path}"],
 "write": ["python3", "{dir}/toy.py", "write", "{path}"]}
```

Commands run with an argument vector, never a shell. `{path}` and `{dir}` are
filled in one pass, and a relative program with a `/` (`./tool.sh`) runs from
the manifest's directory. The read command writes one JSON line (`width`,
`height`, `events`, optional `format` and `header`) and then exactly `events`
16-byte EVCD records to stdout; more or fewer is an error. The write command
reads the same stream from stdin. stderr is drained while the pipes run. A
command that moves no data for `timeout_s` seconds (default 20) is stopped
with its whole process group, and on Linux the command dies with its caller.
A non-zero exit status is an error that names the plug-in. A manifest whose
name or claims are taken is ignored with a message on stderr. Studio runs a
manifest reader only for the file named on its command line, never for an
upload or a library file.
