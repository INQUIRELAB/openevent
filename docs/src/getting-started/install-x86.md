# Installing on x86 Linux

This page builds OpenEvent (`event-vision-sdk`) from source on an x86-64 Linux
machine, installs the `event-vision-sdk` command, and reads a file that ships
with the repository. Tagged source and reproduction releases live on
[GitHub Releases](https://github.com/INQUIRELAB/openevent/releases).

The commands below were run on Ubuntu 22.04 (x86-64) with Rust 1.98.1 and
GCC 11.4, from a fresh copy of the source tree.

## 1. Install the build tools

You need:

- **Rust 1.91 or newer**, with Cargo. Install it with rustup
  (<https://rustup.rs>). The workspace declares `rust-version = "1.91.0"`.
- **A C compiler** (`gcc` or `clang`, found as `cc`). Two dependencies compile
  C code during the build: `zstd-sys` and `unievent-lz4` (LZ4's C block
  decoder, used by the AEDAT 4 reader by default).

On Debian or Ubuntu, `sudo apt install build-essential` gives you the C
compiler.

Check both:

```bash
rustc --version
cc --version
```

## 2. Build the command-line tool

Run every command in this book from the repository root.

```bash
cargo build --release -p unievent-cli
```

The binary is `target/release/event-vision-sdk`. The workspace's release profile
uses whole-program optimisation (`lto = "fat"`, `codegen-units = 1`), so a
release build takes longer than Cargo's default release build.

## 3. Read a sample file

The repository ships a 96 KiB slice of a GenX320 recording. Read it:

```bash
./target/release/event-vision-sdk info crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output:**

```text
file=crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
header.camera_integrator_name=rp1-cfe
header.date=2026-10-07 13:42:47
header.format=EVT21;height=320;width=320
header.generation=320.0
header.plugin_integrator_name=Prophesee
header.plugin_name=hal_plugin_prophesee
header.sensor_name=GenX320
header.serial_number=genx320 10-003c
format=Evt21 geometry=Some(Geometry { width: 320, height: 320 }) word_order=Native
header_bytes=245 payload_bytes=98304
events=11269 on_events=5924 triggers=0 time_shift_us=Some(2686400)
first_txyp=Some((0, 123, 239, 0)) last_txyp=Some((16219, 41, 18, 1))
decode_wall_s=0.000 ev_per_s=74347995
lost_lo=5 lost_hi=unbounded (a file cut on a word boundary leaves no trace in its bytes, so its end stands as Io/Unknown)
ledger={"records":[{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],"anomalies":[],"overlaps":[]}
```

What the lines say:

- The `header.` lines are the file's `% key value` header lines.
- `events=11269`: the file holds 11,269 contrast-detection (CD) events, the
  ordinary events of an event camera. `on_events` counts those of positive
  polarity.
- `first_txyp` and `last_txyp` are the first and last events as
  (time in µs, x, y, polarity). Times start near 0 because the reader
  subtracts the first TIME_HIGH word's time, 2,686,400 µs (`time_shift_us`).
- `decode_wall_s` and `ev_per_s` are timings. They differ from run to run.
- `lost_lo=5 lost_hi=unbounded`: at least 5 events were lost, and no upper
  bound is known. The 5 events came before the first TIME_HIGH word and had
  no time reference. The open upper bound is the file's end: a RAW file has
  no end marker, so the reader cannot rule out a cut.
- `ledger=` is the loss ledger as JSON. `overlaps` lists pairs of incidents
  that may describe the same lost events, so their counts are never added.
  Here it is empty: the two records are disjoint.

[Your first file](first-file.md) reads the same file from Rust and explains
each part of this accounting.

The same command reads the other formats. A DAT file is recognised by its
`.dat` extension, AEDAT 4 and HDF5 by their first bytes:

```bash
./target/release/event-vision-sdk info crates/unievent-aedat/fixtures/sample_small.aedat4
```

```text
file=crates/unievent-aedat/fixtures/sample_small.aedat4
format=Aedat4 compression=None data_table_position=918 file_bytes=3742 packets_in_file=1
stream 0 name=events type=EVTS size=Some(Geometry { width: 640, height: 480 }) source=evs_test_file
events=3 on_events=3 packets_decoded=1
first_txyp=Some((0, 35, 443, 1)) last_txyp=Some((0, 74, 443, 1))
decode_wall_s=0.000 ev_per_s=191816
ledger={"records":[],"anomalies":[],"overlaps":[]}
```

## 4. Install the command

```bash
cargo install --locked --path crates/unievent-cli
```

This puts `event-vision-sdk` in `~/.cargo/bin`, which rustup adds to your `PATH`.
`--locked` builds with the versions in the repository's `Cargo.lock`. To
install somewhere else, add `--root <dir>`; the binary then lands in
`<dir>/bin`. For this book it was installed with `--root`, and Cargo printed:

```text
  Installed package `unievent-cli v1.0.0 (/path/to/openevent/crates/unievent-cli)` (executable `event-vision-sdk`)
```

Run `event-vision-sdk` with no arguments to see its grammar. It prints the usage line
on stderr and exits with status 2 (a usage error):

```text
error: usage: event-vision-sdk info FILE [--stream NAME] | dump-evcd FILE OUT [--stream NAME] | convert IN OUT --to evt2|evt21|evt3 | bench FILE [--reps N] | hash FILE [--seeds N] [--sink each|soa] | capture --secs N --out FILE [--archive FILE --archive-byte-ceiling BPS --archive-frame-ceiling PPS] [live options] | bench --secs N [live options] | latency calibrate|run|audit-buffers ...
```

Every command and option is in the [CLI reference](../reference/cli.md).

## 5. Run a book example

The book's Rust examples are one Cargo package, `docs/examples`. Run one of
them on the same file:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_raw -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

```text
format:   Evt21
geometry: 320x320
events:   11269
lost:     Count { unit: Events, lo: 5, hi: None }
t range:  0 .. 16219 us
```

## Using the SDK from your own crate

Depend on the workspace crates by path from a local checkout (or use the
published crate names once released to crates.io):

```toml
[dependencies]
unievent-raw = { path = "../openevent/crates/unievent-raw" }
unievent-stream = { path = "../openevent/crates/unievent-stream" }
```

[Crate map](../architecture/crate-map.md) says which crate holds what.

## The full check

`cargo xtask ci` is the SDK's acceptance gate: tests, builds for the embedded
targets, fixture checks and a mutation run. It runs on Linux hosts only. See
[Test gate](../contributing/test-gate.md) before you run it; it takes far
longer than the steps above.

## Next

- [Your first file](first-file.md)
- [Installing the Python package](../guides/python-install.md)
