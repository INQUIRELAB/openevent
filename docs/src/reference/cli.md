# OpenEvent command line (`event-vision-sdk`)

The `event-vision-sdk` command reads event files, converts and checks them, and runs
live GenX320 capture and the light-to-code latency test. It is the binary of the
`unievent-cli` crate. Build it from the repository root:

```bash
cargo build --release -p unievent-cli
# the binary is target/release/event-vision-sdk
```

This page lists every command and option the parser accepts, what each one
prints and writes, and its exit status. The grammar comes from
`crates/unievent-cli/src/lib.rs`, `live.rs` and `latency.rs`. Every
transcript below was run on a Linux x86-64 host without a camera,
unless it says it is a recorded Pi run. A `[exit N]` line shows the exit
status; the command does not print it.

## `--help` and `--version`

`--help` prints the usage line and a short summary of each command, then exits
with status 0. `--version` prints the package version and exits with status 0.
Any command line the parser does not match prints the usage line on stderr and
exits with status 2 (a usage error).

```text
$ event-vision-sdk --help
usage: event-vision-sdk diagnose FILE --out JSON_FILE [--stream NAME] | info FILE [--stream NAME] | dump-evcd FILE OUT [--stream NAME] | convert IN OUT [--to FORMAT] [--allow-loss] [--sim K=V,...] | formats | sources | bench FILE [--reps N] | hash FILE [--seeds N] [--sink each|soa] | capture --source video:PATH[?K=V,...] --out FILE [--sim K=V,...] [--secs N] | capture --source udp://|tcp://|aestream://|ros2-dvs://HOST:PORT --out FILE|- [--format evt21|evt2|evt3 --secs N --reorder N --queue N --report JSON --rss-log FILE --plant-stall-at-secs S --plant-stall-ms MS] | send --to udp://|tcp://HOST:PORT (--file RAW | --synthetic EVENTS [--span-us US]) [--rate EV_PER_S --secs N --loop --queue N --report JSON] | capture --secs N --out FILE [--archive FILE --archive-byte-ceiling BPS --archive-frame-ceiling PPS] [live options: --no-clear] | bench --secs N [live options: --no-clear] | latency calibrate|run|audit-buffers ...
Every file command reads every format the SDK opens: RAW, DAT, AEDAT4, HDF5/ECF, MCAP archives, AEDAT2/3,
ATIS, NumPy, dataset HDF5 (DSEC, MVSEC, M3ED, Gen1) and ROS1/ROS2. File options: --format F --stream NAME
--geometry WxH --columns xytp --chip C --convention jaer|raw --time-unit U --timestamp-unit U. hash splits only RAW byte streams.
Options may appear before or after file names. --reps must be positive.
IN and FILE may also name a finite source: synthetic:, or a plug-in source (`event-vision-sdk sources` lists them).
Live options: --source camera:N|genx320:DEV --dev PATH --nbuf N --csi2-regs PATH|none --i2c PATH|none --receiver-helper
              --profile FILE --inject-drop K --inject-stall-at K --inject-stall-ms MS
Use --help for usage or --version for the package version.
bench --compare FILE [--reps N] [--json] [--python PATH]
  Whole-file read, installed Python readers, count and order-independent SHA-256 comparison; installs nothing.
[exit 0]
$ event-vision-sdk --version
event-vision-sdk 1.0.0
[exit 0]
```

`event-vision-sdk` with no arguments, or a command line the parser does not match,
prints the usage line on stderr and exits with status 2. `event-vision-sdk latency`
with no subcommand reports its own usage line as an operational error and
exits with status 1.

## Commands at a glance

| Command | What it does | Platform |
|---|---|---|
| `diagnose FILE --out JSON_FILE [--stream NAME]` | Writes one read-only support bundle | any |
| `info FILE [--stream NAME]` | Header, format, event counts, first and last event, decode speed, loss ledger | any |
| `dump-evcd FILE OUT [--stream NAME]` | Writes every CD event as a 16-byte record | any |
| `convert IN OUT [--to FORMAT] [--allow-loss]` | Writes any registered format from any readable file, keeping absolute sensor time and the input's loss ledger | any |
| `formats` | Lists every registered reader and writer: name, aliases, extensions, magic | any |
| `sources` | Lists every source scheme, live or finite, its origin and whether this machine can open it | any |
| `hash FILE [--seeds N] [--sink each\|soa]` | Event sums and an order-sensitive hash, whole file and under random chunk splits | any |
| `bench FILE [--reps N]` | Decode speed from RAM, median of N runs | any |
| `bench --compare FILE [--reps N] [--json] [--python PATH]` | Whole-file reader times, event counts, digests and peak RAM | Python interpreter required |
| `capture --secs N --out FILE [--archive FILE] [live options]` | Records the camera to a RAW file and optionally an archive, through the session, with its ledger | Linux |
| `bench --secs N [live options]` | The same capture without a file: events per second, CPU, ledger | Linux |
| `capture --source video:PATH --out FILE [--sim K=V,...]` | Simulates events from a video file or a directory of frames and records them, with the capture's ledger | any |
| `capture --source udp://\|tcp://\|aestream://\|ros2-dvs://HOST:PORT --out FILE\|-` | Records a network source through the session, with its ledger ([Live sources over a network](../guides/network-sources.md)) | Linux |
| `send --to udp://\|tcp://HOST:PORT (--file RAW \| --synthetic EVENTS)` | Sends a recording or generated events in the sequenced framing | Linux |
| `latency calibrate --out DIR [options]` | Finds the Pi's ACT LED in the sensor's view | Linux, root |
| `latency run --out DIR --mask FILE --write1-pol on\|off [options]` | Measures LED-to-user-code latency and applies a pass/fail gate | Linux, root |
| `latency audit-buffers BUFFERS_CSV` | Checks an old `buffers.csv` for frames lost without a sequence gap | any |

On a system other than Linux, `capture`, `bench --secs`, `latency calibrate`
and `latency run` return an error: `live capture needs Linux (V4L2)` or
`live latency needs Linux (V4L2)`.

### Which file commands read which formats

| Command | RAW (EVT 2.0, 2.1, 3.0) | DAT | AEDAT 4 | HDF5 / ECF | Other registered formats |
|---|---|---|---|---|---|
| `info` | yes | yes | yes | yes | yes |
| `dump-evcd` | yes | yes | yes | yes | yes |
| `convert` (input) | yes | yes | yes | yes | yes |
| `hash` | yes | no | no | no | no |
| `bench FILE` | yes | yes | yes | yes | yes |
| `bench --compare FILE` | yes | yes | yes | yes | yes |

`bench --compare` also reads MCAP archives through the native reader. See
[Compare readers on your own file](../benchmarks/compare.md) for the measured
operation, reader discovery, digest convention and executable book example.

`info`, `dump-evcd`, `convert` and `bench FILE` open inputs through the unified
format registry (checking magic bytes, extensions and optional `--format`).
`hash` splits RAW EVT byte streams to verify chunk-boundary invariance, so it
operates on RAW files only.

## MCAP capture archives

`info` and `dump-evcd` recognize the MCAP magic before checking the other
formats. They read the SDK's `event-vision-sdk` profile in point-in-time recovery mode,
decode each declared EVT source and boot with its own decoder, and include
recovery uncertainty in the ledger. `--stream ID` selects a numeric MCAP stream
id; an unknown id is an error. Without it, every declared EVT source is read.
Unsupported payload formats are errors. `info` also prints source metadata,
including device identity, archive closure and source completion. A cut archive
may yield a readable prefix with a `TruncatedStream` ledger entry.

## Backend certification (`certify_process`)

There is no `event-vision-sdk certify` subcommand. Backend certification is the Rust
API in `unievent_backend::harness`, described in [Adding a backend](../contributing/backend.md#what-certification-checks).

`certify_process(plan, ProcessJob::new(command, input))` runs one job in a
fresh child process. The application selects a worker mode that calls
`certify_worker` and reconstructs the backend from serialized input. If the
job exceeds its deadline, the parent kills the child, waits for it, and
reports an error containing `timed out`. The worker must not launch detached
descendants; this guarantee covers the direct child.

The closure API `certify(plan, job)` has been removed. All repository
certification callers rebuild their jobs in executable workers. Migrate
application callers by serializing their inputs and opening devices inside
the worker; no public in-thread certification entry remains.

## Exit status

| Status | When |
|---|---|
| 0 | The command finished. For `capture` and `bench --secs`: `clean_except_declared` is true (see below) |
| 1 | An operational error. The message is on stderr, after `error: `. This includes an unreadable file, a `hash` split run that differs, and a live capture that is not `clean_except_declared` |
| 2 | A usage error: unknown command, wrong argument count, unparsable number, unknown option, `--reps 0`, unknown `--to` format, unknown `--sink` value |
| 3 | `latency run`: a gate rule failed (and `--no-gate` was not given). `latency audit-buffers`: the file shows frames lost without a sequence gap |

## How the parser reads arguments

The parser is hand-written. File-mode commands (`info`, `dump-evcd`, `convert`,
`hash`, `bench FILE`) share one parser that separates files from `--key value`
options. It is strict:

- Each command accepts only its own options. An unknown option is a usage error.
- A missing value (`--stream` with nothing after it, or another `--` flag
  after it) is a usage error.
- A duplicate option (`--seeds 4 --seeds 8`) is a usage error.
- The command needs an exact file count. `info FILE --stream` without a name
  is a usage error.
- A value that does not parse as a number is a usage error: `--seeds abc`
  prints `--seeds needs a nonnegative integer, got abc` and exits 2.

`convert` takes `--to` as an option, not a positional argument: the parser
reads `convert IN OUT --to evt3`, with the files and option in any order.

`bench` is the live benchmark when any argument is `--secs`, and the file
benchmark otherwise. `bench --reps 3 FILE` and `bench FILE --reps 3` both
run the file benchmark.

Live options and latency options are read in pairs, option then value, except
`--receiver-helper`, `--no-writes` and `--no-gate`, which take no value.
An unknown option is an error. A number that does not parse is a usage error
(`--nbuf needs a nonnegative integer`). Integer options (`--nbuf`,
`--inject-drop`, `--inject-stall-at`) reject fractional values.

## `diagnose`

```text
event-vision-sdk diagnose FILE --out JSON_FILE [--stream NAME]
```

Writes one JSON support file containing the SDK version, installed Rust and
Cargo versions (or availability errors), platform, kernel, detected video
devices and their sysfs identities, recording metadata, event counts and the
complete loss ledger. `FILE` can be a recorded capture in RAW or MCAP, or any
format supported by `info`; stream selection follows `info`.

Discovery reads Linux sysfs names, driver, device paths, serial numbers and
uevent identity text. It never opens an acquisition, changes controls, probes
I2C or invokes sudo. Other platforms report that device discovery is unsupported.
An unreadable recording is represented by `source.error` so the support file
can still be written. Tool availability failures are recorded in the JSON.

The SDK reads no runtime environment setting that changes event counts. The
bundle records Studio's `HOME` display-mask lookup and the temporary directory
used by the standard library. It excludes unrelated environment variables.
Test-fixture variables are outside this production bundle.

The input is read only. The JSON is synced and atomically replaces the requested
output; aliasing the input is refused. Exit 0 means the bundle was written;
exit 1 means output failure, and exit 2 means invalid command-line arguments.

## `info`

```text
event-vision-sdk info FILE [--stream NAME]
```

Decodes the whole file and prints `key=value` lines: the header fields
(`header.*` for RAW and DAT, `attr.*` for HDF5), the format and geometry,
`events`, `on_events` (polarity 1), the first and last event as
`(t, x, y, p)`, the decode wall time and rate, and the loss ledger as JSON
(see [Loss ledger](../concepts/loss-ledger.md)). `--stream` picks the AEDAT 4
event stream when there are several.

For RAW files it also prints `triggers`, `time_shift_us` (the offset removed
by the default time base, which starts the stream at its first time word) and a
`lost_lo` / `lost_hi` line. The other formats print no `lost_*` line.

```text
$ event-vision-sdk info crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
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
[exit 0]
```

`decode_wall_s` and `ev_per_s` change from run to run. The ledger says 5
events were lost for certain (5 words before the first time word) and puts no
upper bound on the total, because a RAW file's end cannot prove that nothing
followed it.

An AEDAT 4 file lists its streams. Trigger streams are not decoded; they are
counted as `UnsupportedEventClass`:

```text
$ event-vision-sdk info <data-root>/data_extra/aedat4/sample_data.aedat4
file=<data-root>/data_extra/aedat4/sample_data.aedat4
format=Aedat4 compression=Lz4 data_table_position=1594416 file_bytes=1613647 packets_in_file=628
stream 0 name=events type=EVTS size=Some(Geometry { width: 346, height: 260 }) source=DAVIS346_00000668
stream 1 name=frames type=FRME size=Some(Geometry { width: 346, height: 260 }) source=DAVIS346_00000668
stream 2 name=imu type=IMUS size=None source=DAVIS346_00000668
stream 3 name=triggers type=TRIG size=None source=DAVIS346_00000668
events=9193 on_events=9193 packets_decoded=144
first_txyp=Some((1663249605734020, 56, 16, 1)) last_txyp=Some((1663249609547839, 164, 44, 1))
decode_wall_s=0.000 ev_per_s=69934273
ledger={"records":[{"stage":"Decode","cause":"UnsupportedEventClass","frames":0,"packets":0,"words":76,"bytes":0,"events":101,"events_hi":101,"events_kind":"exact","first_offset":null}],"anomalies":[],"overlaps":[]}
[exit 0]
```

## `dump-evcd`

```text
event-vision-sdk dump-evcd FILE OUT [--stream NAME]
```

Writes every CD event of a RAW, DAT, AEDAT 4 or HDF5 file to `OUT` as 16-byte
little-endian records (x u16, y u16, p i16, 2 zero bytes, t i64), with no
header. The layout is in [RAW, DAT and EVCD formats](formats/raw-dat-evcd.md).
It prints the event count and the ledger.

It refuses an `OUT` that is the input file (the same path, a hard link or a
symlink to it). It writes to `OUT.partial-<pid>` and renames that to `OUT`
only after a complete write, so a failed run leaves no partial `OUT`.

```text
$ event-vision-sdk dump-evcd crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw out/slice.evcd
events=11269 out=out/slice.evcd ledger={"records":[{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],"anomalies":[],"overlaps":[]}
[exit 0]
$ od -A d -t x1 -N 32 out/slice.evcd
0000000 7b 00 ef 00 00 00 00 00 00 00 00 00 00 00 00 00
0000016 85 00 dc 00 01 00 00 00 01 00 00 00 00 00 00 00
0000032
$ event-vision-sdk dump-evcd crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
error: crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw -> crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw: output crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw is the input file crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw: refusing to overwrite it
[exit 1]
```

The first record is x 123 (`7b 00`), y 239 (`ef 00`), p 0, t 0. The output
file is 180,304 bytes: 11,269 events of 16 bytes.

## `convert`

```text
event-vision-sdk convert IN OUT [--to evt2|evt21|evt3|dat|aedat4|hdf5|npy|npz|csv|arrow|PLUG-IN] [--allow-loss]
```

Reads any file the opener reads with the `Absolute` time base (sensor time as
recorded, not shifted to start at zero), and writes it with the named writer,
or the writer whose extension `OUT` carries (`.raw` needs `--to`). A lossy
input needs `--allow-loss`; its ledger is then appended to the input's own
`input_loss_ledger` chain (one hop per conversion) and kept in the output, and
a format with no room for it (`npy`) is refused. An input whose ledger
declares Capture/Unknown (a RAW file converted earlier carries one) is
converted without `--allow-loss`: the output keeps the chain with that witness
in its last entry, and the command exits 1 naming it. See
[Format registry and plug-ins](format-registry.md). For RAW targets, the
new header has `converted_from`, `evt`, `format` and `geometry` lines (and
`endianness` for EVT 2.1). Only CD events are written: triggers and other
records are dropped.

```text
$ event-vision-sdk convert crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw out/slice_evt3.raw --to evt3
events=11269 payload_bytes=61068 bytes_per_event=5.419 ledger={"records":[{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],"anomalies":[],"overlaps":[]}
[exit 0]
$ event-vision-sdk info out/slice_evt3.raw
file=out/slice_evt3.raw
header.converted_from=crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
header.evt=3.0
header.format=EVT3;height=320;width=320
header.geometry=320x320
format=Evt3 geometry=Some(Geometry { width: 320, height: 320 }) word_order=Native
header_bytes=149 payload_bytes=61068
events=11269 on_events=5924 triggers=0 time_shift_us=Some(2678784)
first_txyp=Some((7616, 123, 239, 0)) last_txyp=Some((23835, 41, 18, 1))
decode_wall_s=0.000 ev_per_s=64879585
lost_lo=0 lost_hi=unbounded (a file cut on a word boundary leaves no trace in its bytes, so its end stands as Io/Unknown)
ledger={"records":[{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":61068}],"anomalies":[],"overlaps":[]}
[exit 0]
$ event-vision-sdk convert crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw out/slice_x.raw --to evt4
error: --to needs a writer name: no writer named 'evt4'; writers: evt2, evt21, evt3, dat, aedat4, hdf5, npy, npz, csv, arrow
[exit 2]
```

The first event is the same event at the same absolute time: 2,686,400 µs in
the source (shift 2,686,400 plus 0) and in the copy (shift 2,678,784 plus
7,616). The two files start their time base at different time words, so their
shifted times differ. The 5 events the source lost before its first time word
are not in the copy, so the copy's ledger has no `BeforeTimeBase` record.

`convert` holds the whole file's events and the whole encoded output in
memory, writes to a temporary file and renames it to `OUT` after a complete
write (the `TemporaryOutput` pattern). It refuses an `OUT` that is the input.
Encoder
refusals are listed in [Reader errors](errors-readers.md#encodeerror-unievent-evt).

## `hash`

```text
event-vision-sdk hash FILE [--seeds N] [--sink each|soa]
```

Decodes a RAW file once whole, then `N` more times (default 8) in random chunk
sizes, and checks that every run gives the same events in the same order and
the same decoder counters. Seed 0 uses chunks from 1 byte to 2 MiB, odd seeds
1 to 64 bytes, even seeds 1 byte to 64 KiB. It exits 1 if any run differs.
`--sink soa` decodes through the live capture path (batches of columns), and
`each` (the default) one event at a time.

```text
$ event-vision-sdk hash crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw --seeds 3
file=crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw format=Evt21 payload_bytes=98304 sink=each arch=x86_64
sums n=11269 sum_x=1853727 sum_y=1745122 sum_p=5924 sum_t=89573543
whole hash=f13d6d28e1f3532a ledger={"records":[{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],"anomalies":[],"overlaps":[]}
time_high_jumps=0 time_high_jump_us=0 (TIME_HIGH steps past 64 us: holes in sensor time)
split seed=0 max_chunk=2097152 calls=1 n=11269 hash=f13d6d28e1f3532a IDENTICAL
split seed=1 max_chunk=64 calls=3029 n=11269 hash=f13d6d28e1f3532a IDENTICAL
split seed=2 max_chunk=65536 calls=3 n=11269 hash=f13d6d28e1f3532a IDENTICAL
[exit 0]
$ event-vision-sdk hash crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw --sink bad
error: --sink needs each or soa
[exit 2]
```

`hash` decodes through `decode_all()`, the same path as `info`, so its ledger
includes the file's `Io / Unknown` tail record. The `time_high_jumps` line
appears for EVT 2.1 files only.

## `bench FILE`

```text
event-vision-sdk bench FILE [--reps N]
```

Reads a RAW file into memory and decodes it `N` times (default 7), in 1 MiB
slices, counting every event and summing its timestamp. It prints the median,
minimum and maximum rate in millions of events per second. With an even `N`
the "median" is the upper of the two middle runs.

```text
$ event-vision-sdk bench crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw --reps 3
file=crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw format=Evt21 events=11269 reps=3 median_Mev_s=388.6 min=367.2 max=394.3
[exit 0]
```

The rates are timings and change from run to run. The command does not pin
itself to a core; run it under `taskset` for stable numbers.

## `capture` and `bench --secs`: live capture

```text
event-vision-sdk capture --secs N --out FILE [--archive FILE] [live options]
event-vision-sdk bench   --secs N [live options]
```

Both run the GenX320 backend through the session runtime, on Linux, with one
lane. `capture` writes the bytes it receives to `--out FILE` and optionally
writes an MCAP archive to `--archive FILE`. Each option takes one value unless
noted:

| Option | Default | Meaning |
|---|---|---|
| `--secs N` | none, required | Capture time in seconds; must be a finite positive number. Fractions are allowed |
| `--out FILE` | none; `capture` needs `--out` or `--archive` | The RAW file to write. `bench` writes it too if given |
| `--archive FILE` | none | An MCAP archive to write beside the RAW output (or alone). See [Archive and XDC1 format](formats/archive-xdc1.md) |
| `--archive-byte-ceiling BPS` | none | Archive lane byte ceiling, in bytes per second |
| `--archive-frame-ceiling PPS` | none | Archive lane frame ceiling, in frames per second |
| `--dev PATH` | `/dev/video0` | The V4L2 capture device |
| `--nbuf N` | 32 | Capture buffers; must be a positive integer |
| `--no-clear` | off | Takes no value. Disables host stale-tail clearing |
| `--profile FILE` | none | A [profile](configuration.md). Only `transport.v4l2_heap` is used: the DMA heap behind the buffers. Other settings are refused by name |
| `--csi2-regs PATH\|none` | the first `/sys/kernel/debug/rp1-cfe*/csi2_regs`, else `/sys/kernel/debug/rp1-cfe:1f00110000.csi/csi2_regs` | The receiver's counter file, read beside the stream. `none` turns it off |
| `--i2c PATH\|none` | `/dev/i2c-10` | The sensor's register bus. If it cannot be opened, configuration requests are refused and capture goes on. `none` turns it off |
| `--receiver-helper` | off | Takes no value. Permits a `sudo -n` helper when the receiver counter file cannot be opened directly. Without it, an unopenable file disables the counter reader |
| `--inject-drop K` | off | Fault test: drop frame K (counted from 0) on the host before decoding, as a full queue would. Counted as `Transport / QueueOverflow` |
| `--inject-stall-at K` | off | Fault test: after frame K, hold its buffer and sleep, so the receiver runs out of buffers and drops frames in hardware |
| `--inject-stall-ms MS` | 0 | Length of that sleep, in ms |

What the command does, in order:

1. It opens the receiver counter reader (direct or `sudo -n` helper with
   `--receiver-helper`), reads the profile's heap and opens the I2C bus.
2. It opens the V4L2 device with host clearing on by default
   (`--no-clear` turns it off) and starts the backend.
   With `--out`, it creates `FILE` and writes a RAW header (EVT 2.1,
   320 x 320, date, generation, sensor name, recorder version).
3. It subscribes one lane with `credits = max(nbuf, 1024)`, `control = 8`
   and `Required { fail: true }`. The base session pool has
   `credits + Config::default().reserve + 8` slots. An archive adds its own
   reservations separately. A lane out of credit ends the capture instead of
   skipping packets.
4. It decodes every packet it receives (keeping its decoder in step at every
   gap the packets announce), writes the bytes to `FILE`, and calls the
   session's orderly stop after `--secs`.
5. It builds the loss ledger from the backend's accounting and the receiver's
   counters, prints the report, and writes the same report to
   `FILE.ledger.txt`.

The complete report starts with `session_started=true report_incomplete=false
source_accounting="available"`, then one line per topic:
`api="unievent_session" mode=...` (events,
wall time, rates, CPU), `open_s=...` (time to open, streaming time, host CPU),
`frames=...` (frames, period, buffers, heap, device),
`scope="decoder" ...` (decoder counters), `scope="injected_drop" ...` (with
`--inject-drop`), `out=...` (with `--out`), `frame_gap_frames=...`,
`scope="session" tail=...` (session health), `scope="cli" ...`
(`received_records`, `received_data_records`, `received_payload_bytes`,
`admitted_records`), `scope="withheld_bytes" ...` (announced, verified-empty
and unproven bytes),
`csi2=...` (receiver counters as JSON), `archive=...` (with `--archive`),
`ledger=...`, `ledger_clean=...` and `clean_except_declared=...`. If a session
started but final source accounting is unavailable, the sidecar instead keeps
`session_started=true report_incomplete=true source_accounting="unavailable"`,
`frames=null`, `source_events=null`, the observed session health and CLI
progress, and false cleanliness verdicts. See [Reports](formats/reports.md#live-capture-report).

**Exit status of a live capture.** The command prints two verdict lines:
`ledger_clean` (the strict check: `SourceEnded`, zero loss, `Complete` tail,
and `is_clean()`) and `clean_except_declared`. The exit is 0 when
`clean_except_declared` is true. This check accepts a capture where the only
uncertainty comes from declared boundaries: stopping-tail bytes proven to
contain no events, and an optional declared startup gap. It requires
`SourceEnded`, zero lane and source loss, no anomalies, no restarts, and
`is_clean_except_declared()` on the ledger. With host clearing on, announced
withheld bytes must equal the backend's measured stopping-suffix bound and
`verified_empty_bytes`; `unproven_withheld_bytes` must be zero.

On a GenX320 with host clearing, withheld bytes keep the source tail
`Uncertain` and `ledger_clean` false. Proven-empty stopping bytes can still
be declared. An unproven suffix prevents success even when byte totals agree;
every other completion check must pass too. When `clean_except_declared` is
true and the ledger is not strictly clean, the report prints a
`bounded_uncertainty=stopping_word` line with `max_bytes` (the total measured
bound), the frame count, announced bytes, `verified_empty_bytes` and
`unproven_withheld_bytes`.

**When the receiver counters need root.** Without `--receiver-helper`, an
unopenable counter file disables the counter reader (the report says so;
the ledger adds `Capture / Unknown`). With `--receiver-helper`, the command
starts one `sudo -n` shell to read the file on request. `-n` means sudo fails
rather than asks for a password. Pass `--csi2-regs none` to turn it off
entirely.

Invalid live invocations, on a host without the camera:

```text
$ event-vision-sdk capture --secs 1
error: capture needs --out FILE or --archive FILE
[exit 2]
$ event-vision-sdk bench --secs 0 --csi2-regs none
error: --secs needs a finite positive number
[exit 2]
$ event-vision-sdk bench --secs 1 --nbuf
error: --nbuf needs a value
[exit 2]
$ event-vision-sdk bench --secs 1 --frobnicate 3
error: unknown option --frobnicate
[exit 2]
$ event-vision-sdk capture --secs 1 --out out/live.raw --dev /dev/nonexistent --csi2-regs none --i2c none
error: dmabuf stream on /dev/nonexistent (/dev/dma_heap/vidbuf_cached): open /dev/nonexistent: No such file or directory (os error 2)
[exit 1]
$ event-vision-sdk bench --secs 1 --profile out/heap.toml --dev /dev/nonexistent --csi2-regs none --i2c none
error: dmabuf stream on /dev/nonexistent (/dev/dma_heap/system): open /dev/nonexistent: No such file or directory (os error 2)
[exit 1]
```

`out/heap.toml` sets `v4l2_heap = "system"`, and the error shows the heap path
it chose. A profile with unsupported settings stops the command with a message
that names the refused keys:

```text
$ event-vision-sdk capture --secs 1 --out out/live2.raw --profile out/bad_heap.toml --csi2-regs none --i2c none
error: profile out/bad_heap.toml: Type { key: "transport.v4l2_heap", expected: "a device name or path, without `..`" }
[exit 1]
```

A device or profile failure exits before the recording is created, so `FILE`
does not exist. `FILE.ledger.txt` holds a setup-failure report with
`session_started=false` when `--out` was given.

## `latency`

```text
event-vision-sdk latency calibrate --out DIR [options]
event-vision-sdk latency run --out DIR --mask FILE --write1-pol on|off [options]
event-vision-sdk latency audit-buffers BUFFERS_CSV
```

`calibrate` and `run` measure the time from a write to the Raspberry Pi's ACT
LED to the moment the matching events reach user code, through the same
capture path and loss ledger as `capture`. They need Linux, access to the LED,
I2C, video device and heap, the LED at `/sys/class/leds/ACT/brightness` with its trigger
set to `none`, and the LED in the sensor's view. The stream is opened
**without** host clearing, and the command says so on stderr:
`stream: uncleared (host stale-tail clearing disabled)`.

`calibrate` blinks the LED (125 ms apart, `--switches` times), finds the pixels
that respond, and writes `DIR/mask.txt` (one `x,y` per line) and
`DIR/cal.json` (which polarity writing `1` produces, and whether the LED is in
view). `run` schedules slots 3 x `--det-us` to 3 x `--det-us` + 30 ms apart
(15 to 45 ms at the default), each real switch preceded by a control slot with
the same timing and no write. It writes `DIR/summary.json`,
`DIR/slots.csv` and `DIR/frames.csv`, prints the summary, and exits 3 when a
gate rule fails.

| Option | Default | Used by | Meaning |
|---|---|---|---|
| `--out DIR` | none, required | calibrate, run | Output folder; created after device setup |
| `--mask FILE` | none | run, required | `mask.txt` from calibrate |
| `--write1-pol on\|off` | none | run, required | The polarity a write of `1` produces, from `cal.json` |
| `--window-us W` | 0: leave the sensor's | both | Writes the sensor's window register (0x704C). A multiple of 16 in 64..=65520 |
| `--expect-window W` | 0: no check | both | Fails unless the window register reads W |
| `--det-us D` | 5000 | run | Detection window after each write, in µs |
| `--real N` | 400 | run | Real switches; each has one control slot |
| `--switches N` | 80 | calibrate | LED switches |
| `--settle-ms MS` | 1500 | both | Wait before the first switch |
| `--led-cpu N\|none` | 1 | both | Core of the LED thread, or `none` to skip pinning |
| `--dev PATH` | `/dev/video0` | both | Capture device |
| `--nbuf N` | 32 | both | Capture buffers |
| `--csi2-regs PATH\|none` | as for `capture` | both | Receiver counters |
| `--profile FILE` | none | both | Only the capture heap is used |
| `--no-writes` | off | run | Takes no value. Skips scheduled LED writes; the LED is still opened and reset. Requires `--no-gate` |
| `--no-gate` | off | run | Takes no value. Reports the gate but always exits 0 for it |

The gate fails unless, for each polarity: valid real switches and valid
controls are each at least `--real / 2`; no switch is missed; the median
latency is under 1,000 µs and the 99th percentile under 1,500 µs; at most 1% of
valid controls detect a false switch. It also needs zero LED write failures and
a clean ledger. `--no-writes` without `--no-gate` is rejected with
`error: --no-writes requires --no-gate` (exit 2).

`audit-buffers` runs on any system. It reads a CSV with a header line and rows
`k,frame_start_ns,dq_ns,seq,...` and looks for stretches where frame start
times pull ahead of the sequence numbers for good: frames lost with no
sequence gap. It prints one JSON object and exits 3 if any frame is hidden.
These two files are 40 frames 4 ms apart, `k` being the trial number; in
`hidden.csv` every frame start from frame 20 on is one frame period (4 ms)
later, with no gap in `seq`:

```text
$ head -3 out/ok.csv
k,frame_start_ns,dq_ns,seq
0,1000000000,1000500000,0
0,1004000000,1004500000,1
$ event-vision-sdk latency audit-buffers out/ok.csv
{"buffers":40,"period_us":4000.0,"long_single_steps":0,"stretches":0,"frames_hidden":0,"trials_invalidated":[],"stretch_list":[],"stretch_columns":"first index, last index, trial k first, trial k last, frame-start span us, frames hidden","verdict":"clean"}
[exit 0]
$ event-vision-sdk latency audit-buffers out/hidden.csv
{"buffers":40,"period_us":4000.0,"long_single_steps":1,"stretches":1,"frames_hidden":1,"trials_invalidated":[1, 2],"stretch_list":[[16,23,1,2,36000,1]],"stretch_columns":"first index, last index, trial k first, trial k last, frame-start span us, frames hidden","verdict":"FAIL: frames lost with no sequence gap; these trials are invalid and the run fails the ledger rule"}
[exit 3]
```

Invalid latency invocations, on a host without the LED:

```text
$ event-vision-sdk latency run --out out/lat
error: run needs --mask FILE and --write1-pol on|off (from calibrate)
[exit 2]
$ event-vision-sdk latency calibrate --out out/lat --window-us 100
error: --window-us needs a multiple of 16 in 64..65520
[exit 2]
$ event-vision-sdk latency calibrate --out out/lat2 --csi2-regs none
error: /sys/class/leds/ACT/brightness: No such file or directory (os error 2) (trigger none, writable)
[exit 1]
$ event-vision-sdk latency audit-buffers out/missing.csv
error: out/missing.csv: No such file or directory (os error 2)
[exit 1]
```

The `calibrate` run that failed on the LED exited before creating `out/lat2`.

## Surprises

Plan around these:

- A failed device or profile setup exits before the recording file is
  created; there is no header-only RAW file at `--out`.
- `--profile` applies only the capture heap. Other profile settings are
  refused by name.
- `convert`, `hash` and `bench FILE` read only RAW, and say so with a RAW
  header message.

## See also

- [Configuration](configuration.md) for the profile file `--profile` reads.
- [Runtime errors](errors-runtime.md) for the session's `Reason` and `Tail`
  values in the live report.
- [Cause codes](cause-codes.md) for the ledger's stages and causes.
- [First live capture](../getting-started/first-live.md) and
  [Live camera](../guides/live-camera.md) for the same capture from Rust.
- [Written file formats](written-formats.md) for every file the CLI writes.
