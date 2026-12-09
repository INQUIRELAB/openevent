# Live buffers: leases, copies, credits and overflow

A live stream moves through three kinds of memory: the driver's capture
buffers, the session's owned slots, and whatever your consumer keeps. This
page explains who owns each byte at each moment, where the SDK copies, and
what happens when a consumer falls behind.

In short:

- A source **lends** its bytes until its next call. Nothing is copied there.
- The session **copies each admitted packet once**, into a slot it owns.
- Each consumer lane holds **credits**: one per slot it still references.
  When its credits run out, it misses packets, and it is told which.
- Capture **never waits** for a consumer.

## Leases: the source's buffers

A source hands out its bytes as a lease: valid until its next call.

- **V4L2 frames.** On Linux the GenX320 backend reads the receiver's DMA-BUF
  capture buffers (`unievent_backend_genx320::v4l2`). `DmabufStream::next_frame`
  returns a `Frame` that borrows the stream. The buffer goes back to the driver
  only at the next call, so the driver's DMA (direct memory access, the
  hardware writing into memory) can never overwrite bytes you are reading.
- **Packets.** `Backend::poll` returns `Poll::Packet(Packet<'_>)`, which
  borrows the backend until the next poll. The GenX320 backend decodes each
  frame in the receiver's buffer and publishes its words as `RawPacket`s that
  borrow that buffer, uncopied and without a checksum.

Before a buffer goes back to the driver, the V4L2 stream clears it on the CPU,
up to its last non-zero byte. A later, shorter frame then leaves zeros behind,
never an earlier frame's words. This **host clearing** is on for every public
opener: `V4l2Device::open`, `DmabufStream::open` and `genx320_stream`. A buffer
whose cache synchronization fails is taken out of rotation, never queued again
uncleared (`ClearStats::quarantined`). Timing tools can opt out with
`DmabufStream::open_without_clearing` or `genx320_stream_without_clearing`;
the latency tool does.

Recorded Pi evidence (Raspberry Pi 5 with GenX320, pre-release runs, 2026-10-21):

- With clearing on, 1,000,000 frames in five runs of 200,000 showed 0 stale
  words, 0 quarantined buffers and 0 sequence gaps. A control run that skipped
  the sync after the clear showed 279,052 violations, so the check detects the
  fault it guards against.
- Without clearing, 99.7% of frames held words after their end-of-frame marker.
- Clearing cost about 155 µs per frame on the capture thread with no change in
  frame rate, and about 0.86 ms per frame under memory pressure.

See [Linux live capture](../platforms/linux-live.md) for heaps, devices and
permissions.

## The one copy: admission into owned slots

The session's capture thread polls the backend, checks each packet against the
source's declaration (admission), and copies each admitted packet once, in wire
form, into a **slot** of owned storage. From then on every lane reads that slot.
The source's lease can end; the slot stays.

`unievent_session::COPY_POINTS` names every copy the session makes, and
`Session::copies().counts()` counts them:

| Copy point | What is copied | When |
|---|---|---|
| `ADMIT_COPY` | the packet, from the source's lease into a slot | once per stored packet |
| `BATCH_COPY` | decoded events, from slots into `EventBatch` columns | once per packet a `Batcher` appends |
| `CONFIG_COPY` | a Config record's effective values, shared by the deliveries after it | once per stored Config record that confirms values |
| `RECORDER_COPY` | the packet's wire bytes, handed to the archive worker | once per packet a recorder branch receives |

An `Export` shares the slot and copies nothing.

The slots are set by `unievent_session::Config`:

| Field | Default | Meaning |
|---|---|---|
| `slots` | 1024 | Number of slots |
| `slot_bytes` | 4096 | Bytes reserved in each slot when the session starts |
| `max_bytes` | 65536 | Largest packet stored. A slot grows to the largest packet it held, never past this |
| `reserve` | 8 | Slots no lane can take: the capture thread's protected reserve |

With the defaults the slots reserve 4 MiB at start and can grow to 64 MiB. A
packet larger than `max_bytes`, or than the source's declared `max_packet`, is
not stored. Every lane loses it, and `Health::oversize` counts it. A packet
with no free slot is counted in `Health::starved`; the reserve exists so that
this does not happen.

The CRC-32C trailer of a slot's wire bytes is computed lazily: the first time
any holder asks for the wire bytes (`Delivery::wire`, `Delivery::bytes`,
`Export::bytes`), and only once however many lanes ask. A packet read only in
place (`Delivery::packet`) is never checksummed. `Session::crcs()` counts the
trailers computed.

## Credits: what a lane may hold

Each consumer gets its own **lane**, created with `Builder::subscribe(name,
Lane)` before the session starts:

```rust,ignore
pub struct Lane {
    pub credits: usize,   // data packets it may reference at once, queued or exported
    pub control: usize,   // control records and source losses it may hold at once (at least 2)
    pub policy: Policy,
}
```

A **credit** is the right to keep one slot referenced. A lane spends one data
credit for each data packet in its queue or exported by its consumer, and one
control credit for each control record (Config, Clock, Progress, End) or
source loss it holds. The Config record whose values are in effect keeps one
control credit for as long as any delivery carries those values
(`Delivery::values`).

The builder refuses a budget that does not fit. Every lane's `credits +
control`, plus the slots set aside for later lanes (`Builder::spare`), plus the
reserve, must not exceed `slots`, or `subscribe` returns `Refused::Reserve`. A
lane with no data credit or fewer than 2 control credits gets
`Refused::Budget`. Because every credit has a slot behind it, capture always
finds a free slot.

### When credits run out

A data packet that arrives while the lane's data credits are all in use is
handled by the lane's `Policy`:

| Policy | What happens |
|---|---|
| `DropOldest` | The oldest queued data packet that is not exported is replaced by its loss, and the new packet is queued. If every held packet is exported, the new one is missed |
| `DropNewest` | The new packet is missed |
| `Required { fail: false }` | The new packet is missed, as a declared gap |
| `Required { fail: true }` | The new packet is missed and the lane ends with `Reason::Full` |

A missed packet reaches the consumer as `Item::Lost { first, last,
by: LostBy::Lane }`, joined with the missed packets next to it into one range.
When a range includes positions of superseded cumulative progress (a watermark
or counter reading that a later record covers), it is delivered as
`Item::Skipped { first, last, lost }`, where `lost` counts only the records
whose information was missed; the remaining positions were progress that a
later record already says.

`Required { fail: false }` misses data exactly as `DropNewest` does. The two
differ in control records: on a non-recorder `DropOldest` or `DropNewest` lane,
a newer watermark or counter reading replaces an older one the consumer has
not taken yet, and the older position is skipped. On a `Required` lane, every
progress record is kept.

On a non-recorder `DropOldest` or `DropNewest` lane, a control record or
source-loss declaration that exceeds the `control` budget is omitted and
counted, and the lane stays open. On a `Required` or recorder lane, that
overflow ends it with `Reason::ControlOverflow`.

## Hand-over: capture never waits

The capture thread hands items to a lane's queue only if it can take the
queue's lock at once. If the consumer holds it, the items wait in a pending
queue, in order, and `LaneHealth::handoff_misses` counts the attempt. Capture
moves on to the next packet. When the session stops, capture retries a busy
queue for at most `Config::drain` (default 1 s), then reports what it could
not hand over in the lane's terminal record.

A consumer waits with `Subscription::recv(timeout)`. It returns
`Err(RecvError::Timeout)` when nothing came in time, and
`Err(RecvError::Closed)` after it has delivered `Ended`.

## Exports: holding a packet past its delivery

A `Delivery` borrows its slot. Drop it and its credit comes back. To keep the
bytes longer, call `Delivery::export()`. The `Export` keeps the slot and the
lane's credit until the last export of that packet is dropped. The slot is
never reused while it lives, whatever the backend or the session does. An
export even outlives the session.

Exports cost credits: a lane whose consumer keeps every export runs out of
credit and misses everything after.

## Example: exports, credit exhaustion and reported gaps

Source: `docs/examples/src/live_buffers_1.rs`. It does four things:

1. asks for a lane that does not fit 16 slots with a reserve of 8;
2. runs the synthetic source into two lanes of 4 data credits each, `hold`
   (`DropNewest`) and `must` (`Required { fail: true }`), and reads neither
   until the source has ended;
3. on `hold`, exports the first 4 data packets and keeps the exports;
4. reads an export after its delivery is gone, drops 3 exports, finishes the
   session, and reads the last export again.

```rust,ignore
{{#include ../../examples/src/live_buffers_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin live_buffers_1
```

Output:

```text
16 slots, reserve 8, lane of 6 + 4 credits: Some(Reserve)
lane "hold":
  data packets delivered: 4
  skipped 7..=100, 86 lost
  skipped 104..=162, 54 lost
  ended SourceEnded
lane "must":
  data packets delivered: 4
  lost 7..=7 by Lane
  uncertain after 7
  ended Full
credits held by "hold" with its 4 exports alive: 4
CRC trailers computed so far: 0
first export, read after its delivery was dropped: seq 3 in a 100-byte wire packet
CRC trailers computed now: 1
copies: [("admission: lease -> owned slot", 165), ("batch: owned slot -> EventBatch columns", 0), ("configuration: effective values -> shared", 1), ("recorder: wire -> archive worker", 0)]
credits held after dropping 3 exports: 1
after finish: hold lost 140, must lost 159 ended Some(Full)
an export outlives its session: seq 6 still readable
```

Read it like this:

- 6 data credits plus 4 control credits plus the reserve of 8 is 18, more than
  16 slots, so the lane is refused.
- Seqs 1 and 2 are the Clock and Config records. Seqs 3 to 6 are the first 4
  data packets. From seq 7 on, lane `hold` has no data credit left, so it
  misses every data packet. It is told so in two ranges as `Skipped`, because
  both ranges include positions of superseded cumulative progress: older
  progress records that newer ones cover. `lost` counts only the records
  whose information was missed (86 + 54 = 140 of 165 seqs). The control
  records between them that it kept arrive in order: seqs 101 to 103 (the
  last progress records before the source's clock reset, and the Clock record
  that opens epoch 2) and seqs 163 to 165 (the last progress records and End).
- Lane `must` ends at its first miss. The consumer receives what was queued,
  then `Lost 7..=7`, then `Uncertain { after: 7 }` (nothing after seq 7 is
  accounted for), then `Ended(Full)`.
- The 4 exports keep 4 credits after every delivery was dropped. The first
  export still reads its packet. Asking for its wire bytes computes the first
  CRC trailer of the run. Dropping 3 exports gives back 3 credits.
- 165 packets were copied once each at admission. No `Batcher` ran, so no
  events were copied into columns. The one Config record that confirms values
  was copied once. No recorder branch ran, so the recorder copy count is 0.
- The last export is still readable after `Session::finish`.

## Lanes added while running

A viewer can join a running session with `Session::subscribe`. Its credits come
from slots set aside with `Builder::spare` before the start. The new lane
receives every seq after the last one admitted before capture took it; the
seqs before are its own loss, received first as one `Lost { first: 1, .. }`.
When it is dropped and nothing it was given is still referenced, its slots
return to the spare pool.

In the recorded 1 h unattended Pi run (2026-10-21, pre-release tree), a viewer
reconnected every 5 minutes. The first of the 12 viewer lanes joined at the
start. Each later one began with one such loss range, then received about
75,000 packets, with none out of order.

## From packets to events: the Batcher

`Batcher` turns a lane's `Decoded` packets into `EventBatch`es. A batch never
spans a change of configuration or clock epoch, a loss, or a control record:
each of those closes the batch and passes through in order as
`Batched::Item`. A batch appends a whole packet before checking its limits, so
the event count can exceed the limit on the packet that crosses it. A batch
closes at `Limits::events` events (default 4096), `Limits::parts` packets
(256) or `Limits::age` after its first packet (default 50 ms). Age is checked
after each append and limits the next receive wait.

`Batcher::decoding_raw()` also decodes the lane's `RawPacket`s, for a source
that publishes only raw EVT 2.1 words, as the GenX320 backend does. Its decoder
follows the discontinuities the source announces in its counters
(`unievent_backend::Follow`), so it places exactly the words the source's own
decoder placed. Do not use it on the synthetic source: that source publishes
every event both as raw words and as `Decoded` records, so the batches would
hold each event twice.

## Health: the numbers to watch

`Session::health()` allocates its result and locks each dynamic-lane table
entry to clone its reference. The entry locks are the same ones capture's
adoption path uses, so health and capture can briefly wait for each other on
those locks. Allocations and callbacks run outside those locks, and health
never acquires a lane queue lock.

| Field | Meaning |
|---|---|
| `Health::live` | The capture thread beat within `Config::stall` (500 ms) and the session has not ended |
| `Health::admitted`, `refused` | Packets admitted and refused. Bare heartbeats bypass admission and contribute to neither count |
| `Health::source_lost` | Seqs admission found missing |
| `Health::oversize`, `starved` | Admitted packets not stored: too large, or no free slot |
| `LaneHealth::held`, `held_control` | Data and control credits in use |
| `LaneHealth::delivered`, `lost` | Data records the consumer received, and records whose information it missed. Superseded cumulative progress does not contribute to `lost` |
| `LaneHealth::handoff_misses` | Hand-overs that found the queue busy; the items waited in order |
| `Health::crcs` | CRC trailers computed |

See [Completion](completion.md) for the tails in `Health`, and
[Data flow](../architecture/data-flow.md) for the whole path from sensor to
recording.
