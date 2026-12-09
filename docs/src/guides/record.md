# Recording a live session

A recording must never lose data without saying so. This page shows how each
recording path keeps that promise: what it checks before it starts, what
happens when it falls behind, what happens when the disk fails, and what it
leaves on disk.

There are three paths:

| Path | Writes | Keeps |
|---|---|---|
| `event-vision-sdk capture` (CLI) | a RAW file, and `<file>.ledger.txt` beside it | the sensor words the camera published, and the capture's report |
| `record=` in Python (`event_vision_sdk.live.Camera`, `event_vision_sdk.live.replay`) | a RAW file | the sensor words the lane received |
| `Builder::record` with `SessionRecorder` (Rust) | an archive (MCAP, profile `event-vision-sdk`) | every admitted packet byte for byte, every loss as evidence, the sync acknowledgments |

Only the archive keeps packet boundaries, losses and configuration records.
A RAW file keeps the words alone.

## The archive branch

A **recorder branch** is a lane with its own thread that hands every item to a
`PacketRecorder` (the trait in `unievent-session`). `unievent-record` implements
it with `SessionRecorder`, which writes the archive described in
[Recovering archives](read-archive.md).

```rust,ignore
use unievent_record::{FileProbe, Recorder, SessionRecorder, Settings};
use unievent_session::{Builder, Config, Lane, Policy};

let mut archive = Recorder::open_file(path, settings, recording_id, wall_ns, 0)?;
archive.source(&backend.contract(), 0)?;            // the declaration, before the first packet
let recorder = SessionRecorder::new(archive)?;

let mut builder = Builder::new(Config::default())?;
let required = Lane { credits: 512, control: 64, policy: Policy::Required { fail: true } };
builder.record("archive", required, Box::new(recorder))?;
let session = builder.start(backend);
```

`SessionRecorder::new` needs a writer with exactly one source declared. One
worker thread owns the archive and all its file I/O. Each call waits at most
`Settings::sync_stall` (5 s by default). A call that times out or a write that fails ends
the adapter: every later call is refused. A local validation error (an
oversized declaration, an invalid loss range) returns `InvalidInput` without
disabling the adapter. At most 8 workers can be
alive in a process (`MAX_RECORDER_WORKERS`), counting workers stuck in an OS
call after a timeout. A ninth `SessionRecorder` is refused with `WouldBlock`.

## Storage admission

`Recorder::open_file` measures the disk before it writes anything of the
recording. Through its probe it writes `probe_bytes` of data that does not
compress (64 MiB by default), with a `sync_data` every 4 MiB, and takes the
rate. The probe is an anonymous temporary file beside the archive, deleted when
the probe is dropped.

The recorder then compares the rate with the rates you declare in
`Settings::storage`, a `StorageDecl`:

| Field | Meaning |
|---|---|
| `frame_ceiling` | frames per second at the source |
| `byte_ceiling` | bytes per second of every frame |
| `evidence_ceiling` | bytes per second of evidence records |
| `ratio` | file bytes per source byte you expect (1.0 holds for every scene) |

It needs `ratio × byte_ceiling + 79 × frame_ceiling + evidence_ceiling`, plus
the framing of the chunks those rates close each second. When that is more
than 0.9 of the measured rate, `open` fails with
`OpenError::Envelope { need, rate }`, both in bytes per second.

`Settings::default()` declares no source rates: its `frame_ceiling` and
`byte_ceiling` are 0, and `open` refuses it before it probes or creates
anything, with an error naming the rates to declare. Declare them with
`Settings::for_source_rates(&contract, SourceRates { frame_ceiling, byte_ceiling })`,
which adds 1 MiB/s of evidence at `ratio = 1.0` and doubles the whole
requirement, or set `Settings::storage` yourself. `StorageDecl::default()`
holds `frame_ceiling = 65_536`, `byte_ceiling = 256 MiB`,
`evidence_ceiling = 1 MiB` and `ratio = 1.0`; use it only when that is your
source's workload. Zero `probe_bytes`, `frame_ceiling` or `byte_ceiling` is
rejected.

`open_file` validates the declaration, probes the disk, and creates the
archive. It refuses an existing destination with `AlreadyExists`.
The generic `Recorder::open` takes a pre-created `Storage` instead and
skips the path-aware validation; on non-Linux targets `File` is not a
supported `Storage` and `open` returns `Unsupported`.

## The required lane

The archive's lane policy decides what happens when the recorder falls
behind, for example on a slow disk:

| Policy | When the lane's credits run out |
|---|---|
| `Required { fail: true }` | The lane ends `Reason::Full`. The recording stops: the archive gets a `termination` record followed by a closing record with reason `"failed"`, and the capture goes on for every other lane. |
| `Required { fail: false }` | The packet is missed. The archive gets a `session_gap` record naming the missed seqs, then goes on. |
| `DropOldest`, `DropNewest` | For displays, not for recordings. |

The recorder hears of every loss in order:

- `lost(first, last, by)` writes a `session_gap` record, with `by` set to
  `source` or `lane`.
- `uncertain(after)` writes a `termination` record.
- `close(reason)` writes the closing record: `source_end` after a source
  End, `evidence_overflow` after `Reason::ControlOverflow`, `failed` after
  a source, session or recorder-lane failure, and `stop` for a requested
  stop.

## Disk failure

A failed write poisons the writer. It refuses every later record and claims
no durability past the last successful sync. Salvage recovery can still
read individually valid records from the partial chunk. The branch then
fails alone: the session ends that lane with `Reason::BranchFailed`, and
the capture and every other lane go on.

Read the branch's own counters in `Health::branches`:

| Field | Meaning |
|---|---|
| `written` | packets the recorder accepted |
| `unwritten` | packets delivered to the branch that it did not accept: the one that failed, and every one after |
| `failed` | the error, as text |

Read `branches`, not only the archive lane's `LaneHealth`. A branch failure
takes precedence in `LaneHealth::ended`: even when the lane had delivered
every item before the write failed, the lane reports
`ended Some(BranchFailed(...))`. Its `tail` stays uncertain: a recorder
lane is [complete](../concepts/completion.md#complete) only after the
recorder wrote the End record and closed cleanly.

## Final sync and durability

`Settings::level` says when the writer syncs:

| Level | Sync |
|---|---|
| `Level::Close` | only at close |
| `Level::Interval(d)` (default, 1000 ms) | at most every `d`, when bytes were written since the last sync |
| `Level::Chunk` | after every chunk write |

Each sync during the recording is acknowledged in the file by a
`durable_up_to` record. Records still in the open chunk live in process
memory: a crash loses them. A chunk closes at `chunk_raw_bytes` (4 MiB by
default) or at `chunk_age` (1 s).

At close the writer first flushes and syncs the pre-close records (a
**proof sync**). If that succeeds, it writes a `durable_up_to`
acknowledgment. Then it writes the closing record, the container records
and performs a second, **final sync**. If either sync fails, close returns
`DoneUnsynced`; `SessionRecorder` closes with `close_checked`, which
returns the original sync error. A short recording that closed cleanly
recovers with `durability: Covered`: the proof sync's acknowledgment covers
every record before close. It does not cover the closing record or prove the
final sync. See [Storage errors](../reference/errors-storage.md) for
the close states and
[durable](../concepts/completion.md#durable) for what
`Recovery::durability` checks.

The writer keeps its chunk and metadata indexes in two temporary files
beside the archive until it closes. With a custom `Storage`, the indexes
go to the system temporary folder unless the storage overrides
`create_index_spool`.

## Full example

The example records the fake camera of [Operating a live camera](live-camera.md)
three times: once with a declared rate the disk cannot take, once on a
working disk, and once on a disk that fills up after 40 KB. A second lane,
read by the program, stands for a display.

Source: `docs/examples/src/record_1.rs`

```rust,ignore
{{#include ../../examples/src/record_1.rs}}
```

Run it from the repository root, with a folder to write into:

```bash
mkdir -p rec
cargo run --manifest-path docs/examples/Cargo.toml --release --bin record_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw rec
```

**Output** (the measured disk rate differs from disk to disk, and the recovered byte count can differ by a few bytes from run to run):

```text
1. a declared rate of 1 TiB/s
  refused: needs 1099605817182 B/s, the disk took 2318 MB/s
2. a recording on a working disk
  display:  201 packets, ended SourceEnded
  archive:  written 201, unrecorded 0, failed None
  lane archive  ended Some(SourceEnded)
  lane display  delivered 199, lost 0, ended Some(SourceEnded), tail Uncertain { last_committed: 200 }
  source:   tail Uncertain { last_committed: 200 }, stored Uncertain { last_committed: 200 }
  recovered 205 records from 124348 bytes: closed true, stop End, durability Covered
  boot 1/1: uncertain Some(EndUncertain)
3. a disk that fills up after 40 KB
  display:  201 packets, ended SourceEnded
  archive:  written 66, unrecorded 135, failed Some("No space left on device (os error 28)")
  lane archive  ended Some(BranchFailed("No space left on device (os error 28)"))
  lane display  delivered 199, lost 0, ended Some(SourceEnded), tail Uncertain { last_committed: 200 }
  source:   tail Uncertain { last_committed: 200 }, stored Uncertain { last_committed: 200 }
  recovered 49 records from 29754 bytes: closed false, stop Cut, durability None
  boot 1/1: uncertain Some(Cut)
```

Read it by case:

1. The declared 1 TiB/s needs more than the disk took, so `open` refused.
2. All 201 packets reached the archive (`written 201`). It closed
   (`closed true`, `stop End`), with `durability: Covered`: the proof sync
   acknowledged every record written before close. The acknowledgment and the
   closing record come after that sync, so `Covered` does not prove the final
   sync. Its boot is uncertain, `EndUncertain`: each frame of the fake
   camera ends with a marker, the capture withholds it, and an End after
   withheld bytes is never complete (see
   [Operating a live camera](live-camera.md)).
3. The recorder accepted 66 packets before the branch failed with `ENOSPC`, and
   135 packets were unrecorded. This archive-wide count adds the writer's
   `BranchHealth.unwritten` and its lane's `LaneHealth.lost`. The split depends
   on when the write fails: 135/0, 134/1 and 82/53 all account for the same
   135 packets not accepted by the recorder. The example checks, with overflow detection, that
   `written + unrecorded == Health.admitted`. These packet counts include
   controls such as Clock and End. The lane reports `BranchFailed`: the branch
   failure takes precedence in the lane's `ended` field even when the lane
   itself delivered every item. Acceptance does not prove persistence: some
   accepted packets can still be buffered when the disk fails. Recovery finds
   a valid prefix of 49 records; the archive never closed (`stop Cut`).

The display lane is `Policy::DropOldest`. This finite example budgets one
credit per frame, clamped to 64 through 256, so the 199-frame fixture fits
even when the display thread is scheduled late. Larger inputs can exceed
that budget; then the lane drops its oldest packets and counts them as lost.
The display's actual delivery and loss counts remain in the output.

## The CLI and its sidecar

`event-vision-sdk capture --secs N --out FILE` records the camera to a RAW file:

- The file starts with a text header (`% format EVT21;height=320;width=320`,
  `% sensor_name GenX320`, `% date`, `% recorder event-vision-sdk <version>`), then the
  words of every RawPacket the lane received.
- The words are written through a 4 MiB buffer by the thread that reads the
  lane. At the end the buffer is flushed, the file is synced
  (`sync_all`), and the destination directory is synced after the file is
  published.
- The lane is `Required { fail: true }` with `credits = max(nbuf, 1024)`
  and `control = 8`, independently of the DMA-buffer count. The base session
  pool has `credits + Config::default().reserve + 8` slots; archive
  reservations are added separately. If the disk is too slow, the lane ends
  `Full` and the capture ends loudly, instead of skipping packets.
- A write error stops writing. The bytes not written are counted, and the
  ledger records them as `Io / WriteError`.
- After the session, the report it printed (the session's tail, lane losses,
  receiver counters and the ledger as JSON) is written to `FILE.ledger.txt`, on
  every ending that gets that far. A failure to write the sidecar is reported
  on stderr.

The command succeeds (exit 0) when the capture is
[clean except declared](../concepts/completion.md#clean-except-declared) and
no write or archive error happened. A GenX320 stream ends uncertain, but
the capture can still succeed when the stopping bytes and the startup
boundary satisfy the declared-cleanliness checks. The sidecar's
`ledger_clean` and `clean_except_declared` fields say which checks
passed. The flags are in [CLI reference](../reference/cli.md).

## Recording from Python

`record="out.raw"` on `event_vision_sdk.live.Camera` or `event_vision_sdk.live.replay` writes a
RAW file. It flushes the buffer but does not sync the file. Its header
additionally contains `camera_integrator_name`. It writes no sidecar: call
`stop()` and keep its `Ledger` yourself (`Ledger.to_json()`). To write an
archive from Python, use `event_vision_sdk.archive.write` (see
[Filters, representations and persistence](python-process.md)).

## Limits

- **Supervision.** A recorder branch works in a supervised session.
  Supervision forwards each boot's declaration before its packets and sends
  packet-local sequence numbers to the recorder. Loss and uncertainty
  positions use the session's offset. See [Unattended operation](unattended.md).
- **Configuration.** The archive's `Settings::config` is stored as given. No
  path fills it in for you.
