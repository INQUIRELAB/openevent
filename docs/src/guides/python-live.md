# Live capture in Python

`event_vision_sdk.live` runs the SDK's live session from Python: the GenX320 backend,
the capture thread, one lane and the decoder are the Rust ones. You iterate
the live events with the same `stream()` as a file
(see [Reading event streams](python-read-stream.md)).

Hardware capture requires Linux (V4L2). On other systems `event_vision_sdk.live`
imports and exposes `replay`, `available` and the `Camera` class, but
`Camera()` raises `NotImplementedError`.

## Open a session

<!-- no-run: needs a GenX320 camera on /dev/video0 -->
```python
import event_vision_sdk as evs

with evs.live.Camera() as cam:                 # /dev/video0
    for events in cam.stream(delta_t=10_000):
        ...
```

`Camera(dev="/dev/video0", *, nbuf=32, record=None, layout="aos", i2c="auto", heap=None, csi2_regs=None, policy="required", credits=1000)`
opens the device, starts streaming and starts the session:

| Argument | Meaning |
|---|---|
| `dev`, `nbuf` | The V4L2 device and its number of buffers. Buffers are cleared on the host before reuse. |
| `record` | A path: also write the received sensor words to a RAW file (see [Recording](record.md)) |
| `layout` | `"aos"` (structured records) or `"soa"` (columns) for every window |
| `i2c` | `"auto"` opens `/dev/i2c-10` and raises `ReadError` on failure; `None` never opens it; a path must open |
| `heap` | The DMA-BUF heap; by default the GenX320 profile's `vidbuf_cached` |
| `csi2_regs` | Must be `None` (below) |
| `policy`, `credits` | The lane: what it does when your loop falls behind, and how many packets it may hold |

A device that does not open raises `event_vision_sdk.ReadError`.
`evs.live.available(dev)` only tests that the path exists. It never opens the
device, so it is safe while another process holds the camera.

`evs.live.replay(path, ...)` gives the same object over a recorded EVT 2.1 file
instead of the camera. See [Replaying recordings](replay.md#in-python).

What Python does not have:

- **No supervision.** A camera that drops out ends the session. Start a new
  `Camera` yourself.
- **One lane.** A session has one lane, so one stream: a second `stream()`
  raises `RuntimeError`.

### Configuration requests

`cam.configure(facility, value)` queues a configuration transaction through
the backend control interface. `value` is the facility's canonical bytes:

- `sensor.stc` accepts `b"off"`, `b"stc_cut_trail"`, `b"stc_keep_trail"` or
  `b"trail"`.
- `sensor.stc_ms` accepts a four-byte little-endian unsigned threshold from 1
  through 100.

Acceptance queues the request; its Config record reports the eventual outcome.
An absent facility or an invalid value raises `ValueError`. A busy transaction,
exhausted accepted-request history or a stopping/ended source raises
`RuntimeError`.

## Required lane or display lane

The lane's `policy` says what happens when your loop is slower than the
camera and the lane's `credits` run out. A replay waits for your loop instead
(no frame is handed over while the lane is half full), so it never runs out;
the example passes `backpressure=False` to replay as a camera does:

| `policy` | Rust policy | When the lane is full |
|---|---|---|
| `"required"` (default) | `Required { fail: true }` | The lane ends `Full`; once the chunks it delivered are read, the stream raises `ReadError` naming the reason and the ledger's records. |
| `"required_gap"` | `Required { fail: false }` | The data packet is missed and recorded as a gap; the stream goes on. Exhaustion of required control history ends the lane with `ControlOverflow`. |
| `"drop_oldest"` | `DropOldest` | The oldest reachable queued data packet is dropped; if none can be evicted, the new packet is missed. |
| `"drop_newest"` | `DropNewest` | The new packet is dropped. |

Use `"required"` or `"required_gap"` for data you keep, and a drop policy for
a display. Every miss reaches the ledger as a `Transport / QueueOverflow`
record (its packets counted, its events unknown), and an early end as a
`Transport / CoverageGap`. They are kept apart from the capture's own records,
so the two are never added together.

Source: `docs/examples/py/python_live_1.py`

```python
{{#include ../../examples/py/python_live_1.py}}
```

```bash
python docs/examples/py/python_live_1.py crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output:**

```text
required: the stream raised ReadError
  ended Some(Full), lane lost seqs: True, uncertain after a seq: True
  ledger QueueOverflow records: 1, clean: False
required_gap: the stream raised no
  ended Some(SourceEnded), lane lost seqs: True, uncertain after a seq: False
  ledger QueueOverflow records: 1, clean: False
drop_oldest: the stream raised no
  ended Some(SourceEnded), lane lost seqs: True, uncertain after a seq: False
  ledger QueueOverflow records: 1, clean: False
```

Any lane end other than the source's end or a requested `stop()` raises the
same way; iteration never just stops. With `"required"`, the lane ran out of
credit and ended `Full`, the stream raised, and the seqs after the last one received are uncertain. With `"required_gap"` and `"drop_oldest"`,
the lane lost packets and ran to the source's end. In all three, the ledger
holds the lane's losses and `clean` is `False`.

## Live windows

`cam.stream(delta_t=..., n_events=..., start_ts=..., skip_empty=True, max_gap_windows=1000000, max_pending_events=8000000)`
takes the arguments of `Recording.stream`. One difference: a live window also
flushes a partial slice when its first pending event has waited 20 ms or when
the live source reports idle, so a quiet scene still delivers.

## Stop and read the ledger

- `stop()` stops the session in order: the backend finishes the frame it
  waits on, publishes End, and the lane drains. It returns the `Ledger`. A
  session that does not end within 10 s raises `RuntimeError`. Chunks decoded
  but not yet read stay available to the stream.
- Leaving a `with` block calls `stop()`.
- `ledger()` returns the same `Ledger` after the end, and raises
  `RuntimeError` before it.
- `health()` returns a `dict` of strings: `source`, `frames`, `lane_lost`,
  `lane_uncertain_after`, `ended`, `elapsed_s`, `clean`, `ledger_clean` and
  `csi2`; after the end also `tail`, `stored`, `source_lost` and `admitted`;
  and `write_error` when the recording failed.
- `frames` (capture buffers decoded so far), `done`, `clean` and
  `ledger_clean` are properties.

`clean` is `True` only when the source ended
[complete](../concepts/completion.md#complete), the lane received every
packet, nothing failed to write and the ledger knows of no lost event.
`clean_except_declared` is a property of the ledger: it accepts a declared
startup boundary, stopping bytes and a RAW file's declared EOF, but requires
no anomalies and a validated declaration for every incident. An empty,
naturally exhausted replay can satisfy `clean`, although marker-bearing
replays retain tail uncertainty. Read the ledger for the details.

## Receiver counters are not read

The receiver's discard counters need root (a debugfs file, or a helper that
calls `sudo`), so Python never reads them:

- `csi2_regs` must be `None`. A non-`None` string raises
  `NotImplementedError`; an incompatible type such as an integer raises
  `TypeError`.
- The ledger always carries a `Capture / Unknown` record for the unread
  counters, so `ledger_clean` is always `False`.
- `health()["csi2"]` says which readings were not taken.

Source: `docs/examples/py/python_live_2.py`

```python
{{#include ../../examples/py/python_live_2.py}}
```

```bash
python docs/examples/py/python_live_2.py crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output** (on a machine without a camera):

```text
camera node present: False
first window: 834 events
done after the with block: True, frames decoded: 36
  Decode/BeforeTimeBase: events Interval(exactly 5)
  Capture/Unknown: events Interval(at least 0)
tail Uncertain { last_committed: 37 }, clean False, ledger_clean False
csi2: {"OVERFLOW":null,"INACTIVE":null,"UNMATCHED":null,"LEN_LIMIT":null,"window":"OVERFLOW/INACTIVE/LEN_LIMIT pre->post; UNMATCHED pre->last (last->post = shutdown, reported)","reads":5,"wrap_bound":{"min_wrap_s":0.0536,"max_gap_s":0.0000,"timed":false,"excluded":false,"streamon_s":0.000,"streamoff_s":0.000},"pre":"not read (csi2_regs=None)","on":"not read (csi2_regs=None)","first":"not read (csi2_regs=None)","last":"not read (csi2_regs=None)","post":"not read (csi2_regs=None)","note":"ReceiverDiscard counts packets; a FrameGap or SequenceGap record can witness the same loss: do not add them","unknown":["OVERFLOW unreadable: not read (csi2_regs=None)", "INACTIVE unreadable: not read (csi2_regs=None)", "UNMATCHED unreadable: not read (csi2_regs=None)", "LEN_LIMIT unreadable: not read (csi2_regs=None)", "counter wrap not excluded: read times unknown (sudo helper)"]}
Camera(csi2_regs=...): NotImplementedError: csi2_regs: receiver counters are not read from Python; pass None
```

The first-window event count and frame count vary by the replay pacing race.
The ledger of the stopped replay holds two records:

- `Decode / BeforeTimeBase`: 5 events whose words came before a TIME_HIGH
  word the decoder could rely on, counted exactly.
- `Capture / Unknown`: the unread receiver counters.

To read the receiver counters, capture with the CLI
(`event-vision-sdk capture ... --csi2-regs PATH`) or in Rust (`Genx320::with_receiver_from`).
