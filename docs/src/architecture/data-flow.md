# Data flow

This page follows data through event-vision-sdk on its four paths: reading a file,
capturing live, recording, and handing events to a viewer or to Python. For
each path it says who owns the bytes, where they are copied, and where a loss
is counted.

Three words recur:

- **Owner**: the code that may free or reuse a buffer.
- **Copy point**: a place where bytes are copied into new memory.
- **Loss boundary**: a place where data can be dropped, and the counter or
  record that says so.

## The four paths at a glance

```mermaid
graph LR
    file[File on disk] --> reader[Reader + decoder]
    reader --> batch[EventBatch columns]
    reader --> ledger[LossLedger]

    device[Device / generator / recording] --> backend[Backend]
    backend -->|packet lent until next poll| capture[Session capture thread]
    capture -->|copy 1: admission| slot[Owned slot]
    slot -->|shared reference| laneA[Lane: your consumer]
    slot -->|shared reference| laneB[Lane: recorder branch]
    laneA -->|copy 2: batching| batches[Batch of EventBatch]
    laneB -->|wire bytes + copy| archive[MCAP archive]
```

The file path has no session. The live, recording and display paths all pass
through one session, which copies each packet once and then shares it.

## File path

A reader owns its file handle, one read buffer and its decoder. For a RAW
file, `RawReader::next_chunk` reads up to one chunk (256 KiB by default) into
the reader's own buffer, decodes it, and pushes the events into the sink you
pass. With `SoaSink`, the events land in the columns of your `EventBatch`.

| Step | Owner | Copy point | Loss boundary |
|---|---|---|---|
| File to read buffer | reader | the `read` call | a short file: the ragged tail at end of file |
| Read buffer to sink | your sink | decoding writes each event into the sink | words the decoder cannot place: before the time base, out of geometry, ragged tail |
| Sink to your code | you | none: you read the columns in place | none |

Every decode loss goes to the reader's `LossLedger`, by stage and cause.
[Loss ledger](../concepts/loss-ledger.md) explains how the counts work, and
the reading guides ([RAW](../guides/read-raw.md),
[AEDAT 4](../guides/read-aedat4.md), [HDF5](../guides/read-hdf5.md)) give
each format's causes.

## Live path

The live path has three owners in turn: the backend, the session, and the
lanes.

### Backend: a lent packet

A backend publishes one packet per `poll`. The packet borrows the backend
until the next poll, so nothing is copied here. Each backend states its own
rule in its declaration (`Resources::memory`). The GenX320 backend says:

> frames are decoded in the receiver's buffer, lent until the next frame;
> each packet lends that buffer's bytes, uncopied and unchecksummed, until
> the next poll

The synthetic and replay sources make the same promise for their own
buffers. [Live buffers](../concepts/live-buffers.md) covers the V4L2 side.

### Session: one copy, then shared

The session's capture thread polls the backend, checks each packet
(`Packet::validate`, then `Admission::admit` against the declaration), and
copies each admitted packet once into a slot of owned storage. Every lane
then gets a reference to that slot. No lane gets its own copy.

The session names its copy points in `COPY_POINTS` and counts them in
`Session::copies()`:

| Copy point | What is copied | When |
|---|---|---|
| `admission: lease -> owned slot` | the packet's wire bytes | once per stored packet |
| `batch: owned slot -> EventBatch columns` | decoded events | once per packet a `Batcher` appends |
| `configuration: effective values -> shared` | a Config record's effective values | once per stored Config record that confirms values |
| `recorder: wire -> archive worker` | the packet's wire bytes, handed to the recorder's worker thread | once per packet a recorder branch receives |

Two things are not copies:

- `Delivery::packet()` reads the packet in place: no copy, no CRC check.
- `Delivery::export()` returns an `Export` that keeps the slot alive after
  the delivery is dropped. The lane's credit stays in use until the last
  reference goes.

The CRC trailer is computed lazily. A packet nobody asks for in wire form
(`Delivery::wire()`, a recorder) is never checksummed. One that is asked for
is checksummed once, whatever the number of holders. `Session::crcs()`
counts them.

Storage is fixed when the session starts. `Config::default()` gives 1,024
slots of 4,096 bytes each, growing to at most 64 KiB (`max_bytes`), with a
reserve of 8 slots for the capture thread. The Python live module sizes its
pool from the requested data credits: `credits + 8 + Config::default().reserve`
slots, each sized for one backend packet. Its `nbuf` is separate from that
budget. The CLI uses
`credits = max(nbuf, 1024)` data credits and `control = 8`, independently of
the DMA-buffer count. Its base pool has
`credits + Config::default().reserve + 8` slots of 64 KiB, with archive
reservations added separately.

### Lanes: each consumer has a budget

A lane is one consumer's queue. Its `Lane` budget holds:

- `credits`: data packets it may hold at once, queued or exported;
- `control`: control records (Config, Clock, Progress, End) and source
  losses it may hold at once, at least 2;
- `policy`: what happens when the credits run out.

The capture thread never waits for a consumer. When a lane is full, its
policy decides:

| Policy | When the lane is out of data credits |
|---|---|
| `DropOldest` | evict the oldest queued data packet it can reach (not an exported one), else miss the new one |
| `DropNewest` | miss the new packet |
| `Required { fail: false }` | miss the new packet as a declared gap |
| `Required { fail: true }` | end the lane with `Reason::Full` |

No policy slows the source down. Even a `Required` lane loses data when its
consumer falls behind. Only its budget protects it. On a `Required` or
recorder lane, a control record or source-loss declaration that exceeds the
`control` budget ends the lane with `Reason::ControlOverflow`. On a
non-recorder `DropOldest` or `DropNewest` lane, excess controls are omitted
and counted, and the lane stays open.

### Where the live path counts a loss

| Where | What is lost | Where it is reported |
|---|---|---|
| Before the acquisition boundary | events the source never read, or bytes it read and cannot publish | the backend's counters, carried as `Evidence` on packets (for example the GenX320's withheld bytes); End's tail is then `Uncertain` |
| Admission | missing seqs, missing or overlapping source bytes, refused packets | `Health::source_lost`, `bytes_missing`, `overlaps`, `refused`; every lane receives a source-loss position (on a non-recorder dropping lane whose control budget is full, the position may be omitted and counted as a lane omission instead) |
| Session storage | a packet with no free slot, or larger than `max_bytes` or the declared `max_packet` | `Health::starved`, `Health::oversize`; every lane loses it |
| Lane | packets its policy dropped, or seqs after the lane ended | `LaneHealth::lost`; the consumer receives `Item::Lost { by: LostBy::Lane }` or, when the range includes positions of superseded cumulative progress, `Item::Skipped { first, last, lost }` where `lost` counts only records whose information was missed. `Item::Uncertain { after }` follows once the lane has ended |

A bare heartbeat (a heartbeat with no counter readings and no extensions)
bypasses admission. It is not stored, not handed to any lane, and does not
contribute to `Health::admitted` or `Health::refused`. It proves liveness
only.

Completion is kept apart at three levels. `Health::tail` is the source's End
record as admitted. `Health::stored` is `Complete` only when every packet
before End was admitted and stored. Each `LaneHealth::tail` is `Complete`
only when that consumer received End and its lane missed nothing.
[Completion](../concepts/completion.md) defines each label.

## Example: copies and losses on the live path

This program runs the synthetic source, with every 7th generated event
dropped before the acquisition boundary. It reads one lane, `archive`, as
batches. A second lane, `viewer`, has 2 data credits and 4 control credits,
and is read only after the archive lane has ended.

Source: `docs/examples/src/data_flow_1.rs`

```rust,ignore
{{#include ../../examples/src/data_flow_1.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin data_flow_1
```

**Output:**

```text
archive: 823 decoded events, source counter dropped = Some(137), ended SourceEnded
viewer: 6 packets received, 120 seqs lost by the lane, ended SourceEnded
source: admitted 141, seqs lost before the session 0, tail Uncertain { last_committed: 140 }, stored Uncertain { last_committed: 140 }
lane archive: delivered 120, lost 0, tail Uncertain { last_committed: 140 }
lane viewer: delivered 2, lost 120, tail Uncertain { last_committed: 140 }
copy point "admission: lease -> owned slot": 141
copy point "batch: owned slot -> EventBatch columns": 48
copy point "configuration: effective values -> shared": 1
copy point "recorder: wire -> archive worker": 0
CRC trailers computed: 0
```

The same output came back on five runs in a row. Read it line by line:

- **Before the boundary.** The source generated 960 events (24 windows of
  40) and dropped every 7th: 137 events. The session cannot see those. The
  source's own counter reports them, and the archive lane read it from the
  heartbeats that carry the counter. The other 823 events arrived.
- **Admission.** 141 packets were admitted and none were missing. The
  source's tail and the stored tail are both `Uncertain` because the
  synthetic source does not declare its stream complete.
- **Bare heartbeats.** The bare heartbeats (one per three windows) bypass
  admission and are not stored or counted in `admitted`. All 141 admitted
  packets were copied into slots. The archive lane's `delivered 120` counts
  data records only; the 21 control records (Clock, Config, Progress records
  and End) do not contribute to `delivered`.
- **Batching.** 48 packets were copied into batches. These are the
  `Decoded` packets: 2 per window, because 40 events do not fit one
  512-byte packet. The `RawPacket`s carry the same events as EVT 2.1 bytes.
  A plain `Batcher` passes them through as items. `Batcher::decoding_raw()`
  decodes them instead, for a source that publishes only raw words. Do not
  use it on the synthetic source, or every event is counted twice.
- **Batch evidence.** A `Batch` keeps each packet's seq, configuration
  reference, clock epoch and counter readings. Readings from packets that
  carry them are collected in `Batch::evidence` as `PacketEvidence { seq,
  readings }` entries, in packet order. Packets without readings have no
  entry.
- **The viewer lane.** Nobody read it during the run. With 2 data credits
  it dropped its oldest data packets as new ones came, and each loss was
  reported to it as a lane loss (or a skip, for superseded progress). As a
  `DropOldest` lane, control records that exceed its 4-credit budget are
  omitted and counted, and the lane stays open. One slow consumer did not
  affect the other. A viewer needs a control budget for the control records
  it may fall behind on, or it omits the evidence of what it missed.
- **CRC.** Nothing asked for wire bytes, so no CRC was computed.

## Recording path

A recorder is a lane with its own thread. `Builder::record(name, lane,
recorder)` takes any `unievent_session::Recorder`. The branch receives the
lane's items in order and passes each packet's wire bytes to the recorder,
so the session computes the packet's CRC trailer here.

`unievent_record::SessionRecorder` is the archive implementation. It writes
the MCAP archive described in [Archive and XDC1 format](../reference/formats/archive-xdc1.md).
Its data flow:

| Step | Copy point | Loss boundary |
|---|---|---|
| Lane to branch thread | none (a shared reference) | the lane's own policy, as above |
| Branch to `SessionRecorder` | the packet's wire bytes, handed to the recorder's worker thread | a packet larger than the declared `max_packet` fails the recorder |
| Worker to file | the archive writer's encoding (XDC1 for EVT 2.1) | a write error, or a call that takes longer than `Settings::sync_stall` |

This copy is counted in the session's `COPY_POINTS` as `RECORDER_COPY`.
Each packet call waits for the worker's reply, up to `sync_stall`, before
the next one.

A recorder error ends only its own lane, with `Reason::BranchFailed`.
Capture and every other lane go on. `Health::branches` reports what the
branch wrote (`written`) and what it received but did not write
(`unwritten`).

Two limits to know:

- `event-vision-sdk capture --out FILE` and the Python live module do not use this
  path. They read one lane, decode its `RawPacket`s themselves, and write a
  RAW (EVT 2.1) file with a text header.
- `SessionRecorder::close` maps each lane-end reason to an archive close
  reason: `SourceEnded` to `SourceEnd`, `ControlOverflow` to
  `EvidenceOverflow`, `Stopped` to `Stop`, and every other reason
  (`SourceFailed`, `BranchFailed`, `CapturePanicked`, `CaptureSilent`,
  `Full`, `Dropped`) to `Failed`.

[Recording](../guides/record.md) shows how to set this up.

## Display and Python paths

### A viewer lane

A viewer is an ordinary lane, usually with a small budget and `DropOldest`,
as in the example. A viewer that reconnects subscribes again on the running
session with `Session::subscribe`. Its slots come from those set aside with
`Builder::spare`. The seqs before it joined are reported to it as one lane
loss.

### Python file reading

The Python reader decodes into chunks that own their columns. The NumPy
arrays you receive are views of that memory, not copies. Each view's `base`
holds a reference to its chunk, so the memory lives as long as any view does.
A buffer goes back to its pool only when the last view is gone.
[Reading event streams](../guides/python-read-stream.md) shows the lifetimes.

### Python live capture

`event_vision_sdk.live` runs the same session with one lane named `python`. It
decodes that lane's `RawPacket`s into chunks, keeps its decoder in step at
every announced gap, and builds the ledger from the backend's accounting
when the session ends. It reads no receiver counters, and the ledger says
so. [Live capture from Python](../guides/python-live.md) covers its options.
