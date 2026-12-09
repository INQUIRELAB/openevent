# OpenEvent

Read, decode, filter, represent and record events from neuromorphic event
cameras, from Python, Rust or the command line. In Python, `pip install` the
wheel and `import openevent`; the [Quickstart](quickstart.md) goes from install
to a trained detector in five steps. The Rust crates and the CLI read the same
formats and keep the same loss ledger.

On names: the Python package imports as `openevent`, and the same modules are
also importable under their original name, `event_vision_sdk`, which most pages
of this book use. The wheel is distributed as `event-vision-sdk`, and the Rust
command-line tool is built as `event-vision-sdk`.

## What it does

| Capability | Rust | Python | CLI |
|---|:---:|:---:|:---:|
| Read RAW (EVT2, EVT2.1, EVT3) | yes | yes | yes |
| Read legacy DAT | yes | yes | yes |
| Read AEDAT 4 (uncompressed, LZ4, Zstd) | yes | yes | yes |
| Read HDF5/ECF | yes | yes | yes |
| Write RAW | yes | yes | yes |
| Write DAT | yes | yes | - |
| Dump [EVCD](reference/formats/raw-dat-evcd.md) | - | - | yes |
| Region of interest, pixel mask and background-activity filtering | yes | yes | - |
| Event count, time surface, voxel grid | yes | yes | - |
| Loss ledger (counts, incidents, witnesses) | yes | yes | yes |
| Archive recording (MCAP + XDC1) | yes | yes | yes |
| Archive recovery (strict / point-in-time / salvage) | yes | yes | - |
| Live GenX320 capture (Linux) | yes | yes | yes |

Entry points behind the table:

- The CLI is the `event-vision-sdk` command. `event-vision-sdk info FILE` and
  `event-vision-sdk dump-evcd FILE OUT` read RAW, DAT, AEDAT 4 and HDF5 files. The CLI
  treats a file as DAT only when its name ends in `.dat`.
  `event-vision-sdk dump-evcd` writes delivered CD events as 16-byte records (EVCD).
  `event-vision-sdk convert IN OUT [--to FORMAT]` writes any registered format (RAW,
  DAT, AEDAT4, HDF5, NumPy, CSV, Arrow and plug-ins) from any readable file. CLI capture writes session archives through
  `--archive`; there is no general top-level archive command. `event-vision-sdk formats` lists every reader and writer.
- In Python, `event_vision_sdk.write_raw` and `event_vision_sdk.write_dat` write files.
  `event_vision_sdk.archive.write` records an archive and `event_vision_sdk.archive.inspect`
  reports on one. `event_vision_sdk.open(path, archive_mode=...)` reads an archive
  with the recovery mode you choose.

Three terms in the table:

- A **loss ledger** records what was not delivered, at which stage and for
  which cause, with a lower and an upper bound on each count. See
  [Loss ledger](concepts/loss-ledger.md).
- An **archive** is an MCAP container file that holds a recording's event data
  as packets, with a checksum on every record. XDC1 is the SDK's coding for
  EVT 2.1 data inside it. See [Recovering archives](guides/read-archive.md).
- A **background-activity filter** removes isolated events. See
  [Filtering events](guides/filters.md).

## Status

Version **1.0.0**. Apache-2.0. Rust edition 2021.

Rust versions:

- The SDK crates declare `rust-version = "1.91.0"` in the root `Cargo.toml`.
  Every SDK crate inherits this declaration. The gate checks the workspace
  declaration against every locked dependency's declared minimum.
- The examples in this book were built and run with Rust 1.98.1.

## Crate overview

The workspace holds 42 members: 40 crates, Studio and the `xtask` build tool, in six
groups:

- **Portable vocabulary and kernels**: `unievent-clock`, `unievent-core`,
  `unievent-stream`, `unievent-evidence`, `unievent-contract`, `unievent-evt`,
  `unievent-filter-k`
- **File readers, representations and GPU kernels**: `unievent-raw`,
  `unievent-aedat`, `unievent-lz4`, `unievent-hdf5`, `unievent-repr`,
  `unievent-datasets`, `unievent-open`, `unievent-parallel`, `unievent-ros2`,
  `unievent-gpu`, `unievent-rvt-cpu`, `unievent-corners`, `unievent-sim-gpu`
- **Acquisition and orchestration**: `unievent-backend`,
  `unievent-backend-synthetic`, `unievent-backend-replay`,
  `unievent-backend-genx320`, `unievent-backend-imx636`, `unievent-usb-host`,
  `unievent-backend-net`, `unievent-backend-video`, `unievent-capture`,
  `unievent-session`
- **Configuration and storage**: `unievent-profile`, `unievent-codec`,
  `unievent-record`, `unievent-store`
- **User interfaces**: `unievent-cli`, `unievent-py`, `unievent-c`, `unievent-show`,
  `event-vision-sdk-studio` (`apps/studio`)
- **Development tooling**: `unievent-conformance`, `unievent-perf`, `xtask`

See [Crate map](architecture/crate-map.md) for the dependency diagram.

## Quick start: read a RAW file

In Python, `events_lost` is a property of the ledger:

```python
import event_vision_sdk as evs

rec = evs.open("recording.raw")
events = rec.read()
print(f"{len(events)} events, geometry {rec.geometry[0]}x{rec.geometry[1]}")
print(f"lost: {events.ledger.events_lost}")
```

The same in Rust, where `events_lost()` is a method:

```rust
use unievent_raw::RawReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut reader = RawReader::open("recording.raw")?;
    let (batch, ledger) = reader.read_all()?;
    println!("{} events, geometry {}x{}",
        batch.len(), batch.geometry.width, batch.geometry.height);
    let lost = ledger.events_lost();
    println!("lost: {lost:?}");
    Ok(())
}
```

## Running the examples

The repository holds runnable examples in `docs/examples/`: 61 Rust
programs and 15 Python scripts. The tables below list the file-reading
examples. Every other example is shown, with its command and output, on the
page that uses it. Run every command from the repository
root. Replace `<recording.raw>` with the path of a recording.

Rust:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_raw -- <recording.raw>
```

Python (install the package first, see
[Installing the Python package](guides/python-install.md)):

```bash
python docs/examples/py/read_raw.py <recording.raw>
```

### Rust programs

Each program is `docs/examples/src/<name>.rs` and runs with
`--bin <name>`. It takes one argument, the input file, except where the
table says otherwise.

| Program | What it does | Input |
|---|---|---|
| `read_raw` | Reads a RAW file; prints format, geometry, event count, loss and time range | `hand_spinner.raw` |
| `read_dat` | Reads a DAT file; prints geometry, event count, loss and time range | `spinner.dat` |
| `read_aedat4` | Lists the streams of an AEDAT 4 file and reads its events | `sample_data.aedat4` |
| `read_hdf5` | Reads an HDF5/ECF file; prints geometry, event count, loss and time range | `hand_spinner.hdf5` |
| `read_archive` | Writes a RAW file into an archive, recovers the archive and checks the payload | two arguments: `crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw` and the path of the archive to write |
| `filter_events` | Filters four events built into the program | none |
| `build_repr` | Builds the three representations from five built-in events | none |
| `count_events` | Prints event count, duration and event rate of a RAW file | `hand_spinner.raw` |
| `loss_ledger` | Prints the loss ledger of a RAW file as JSON | `hand_spinner.raw` |

### Python scripts

Each script is `docs/examples/py/<name>.py` and takes the input file as its
first argument.

| Script | What it does | Input |
|---|---|---|
| `read_raw.py` | Opens and reads a RAW file; prints summary and loss | `hand_spinner.raw` |
| `read_stream.py` | Streams a RAW file in 100 000 µs windows; prints trigger keys | `hand_spinner.raw` |
| `stream_soa.py` | Streams a RAW file in fixed-size slices as columns | `hand_spinner.raw` |
| `views_and_copies.py` | Shows which arrays of a read are read-only and which copies are writable | `hand_spinner.raw` |
| `filter_events.py` | Filters a RAW file with a background-activity filter | `hand_spinner.raw` |
| `filter_roi.py` | Adds a region of interest and a pixel mask to the filter | `hand_spinner.raw` |
| `build_repr.py` | Builds the three representations from a RAW file | `hand_spinner.raw` |
| `write_and_archive.py` | Converts a loss ledger to JSON and back, writes RAW, DAT and archive files into a temporary folder and reads them back | `hand_spinner.raw` |

### Sample recordings

Except for `read_archive`, the inputs named in the tables are published
samples:

- `hand_spinner.raw` is one of Prophesee's RAW samples (EVT2, 640x480).
  `hand_spinner.hdf5` is Prophesee's HDF5 file of the same recording, and
  `spinner.dat` is Prophesee's DAT sample.
- `sample_data.aedat4` is an iniVation AEDAT 4 sample.

They are not part of the repository. The SDK's tests read them from a
reference-data folder. `cargo xtask ci --data-root <dir>` points the gate
at that folder; without it, the reference comparisons are labelled `NOT RUN`
and pass. Inside the folder the samples are here:

| File | Subfolder |
|---|---|
| `hand_spinner.raw` (and the other five Prophesee RAW samples) | `data/` |
| `spinner.dat` | `data_extra/` |
| `sample_data.aedat4` | `data_extra/aedat4/` |
| `hand_spinner.hdf5` | `data_extra/hdf5/` |

The repository does ship four small files, which the tests also read. With
them you can run every example straight after cloning. The RAW file is an
input for `read_raw`, `count_events`, `loss_ledger`, `read_archive` and all
eight Python scripts. The AEDAT 4 and HDF5 files are inputs for
`read_aedat4` and `read_hdf5`. The matching guides print the output for the
published sample and for the file in the repository. The archive is read
with `recover`, see [Recovering archives](guides/read-archive.md).

| Format | File | Content |
|---|---|---|
| RAW | `crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw` | 96 KiB of a GenX320 recording (EVT 2.1, 320x320) |
| AEDAT 4 | `crates/unievent-aedat/fixtures/sample_small.aedat4` | 3 events |
| HDF5 | `crates/unievent-hdf5/fixtures/tiny_1.hdf5` | 1 event |
| Archive | `crates/unievent-conformance/fixtures/archive_v1.mcap` | 35 records |

There is no shipped DAT file. Make one from the shipped RAW file with the
Python package (see [Installing the Python package](guides/python-install.md)),
then read it with `read_dat`:

```bash
python -c "import event_vision_sdk; event_vision_sdk.write_dat('hand_wave2_slice.dat', event_vision_sdk.read('crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw'))"
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_dat -- hand_wave2_slice.dat
```

The first command writes `hand_wave2_slice.dat` in the current folder. In
Rust, `unievent_raw::dat::write_dat` writes the same format, see
[Reading DAT files](guides/read-dat.md#writing-dat).

## Conventions used in this book

- Crate names (`unievent-raw`, `unievent-core`), Rust imports, CLI commands
  and file-format identifiers are written exactly as you type them.
- All timestamps are in microseconds unless stated otherwise.
- Commands run from the repository root.
