# Operating a live camera

A **backend** is a source of packets: a camera, a recording, a generator. A
**session** polls one backend on its own capture thread and hands every packet
to its lanes (see [Your first live capture](../getting-started/first-live.md)).
This page covers what you do with the backend itself: read what it declares,
ask it to change a setting, see what the change did, and live through a
disconnect.

The SDK has one camera backend, `Genx320` in `unievent-backend-genx320`. It
drives a Prophesee GenX320 sensor behind a Linux V4L2 receiver. The example
on this page runs the same backend over the crate's fake device, so it runs on
any machine. Only the line that opens the device differs.

## Open the camera

On Linux, open the V4L2 device and hand it to the backend:

```rust,ignore
use unievent_backend_genx320::v4l2::{I2c, V4l2Device, I2C_BUS};
use unievent_backend_genx320::{heap_path, Genx320, Options};

let i2c = I2c::open(I2C_BUS).ok();          // the sensor's registers, /dev/i2c-10
let device = V4l2Device::open("/dev/video0", 32, &heap_path("vidbuf_cached"), i2c)?;
let backend = Genx320::new(device, Options::default())?;
```

- `V4l2Device::open` requests 32 buffers from the V4L2 driver and allocates
  as many as the driver grants, from the DMA-BUF heap
  `/dev/dma_heap/vidbuf_cached`. `heap_path` turns a heap name into that
  path and leaves a full path as it is.
- Every buffer is cleared on the host before it is queued again. This is the
  default for every public opener. `V4l2Device::open_clearing(..., Clearing::OFF)`
  turns it off; only timing tools should do that, because a reused buffer then
  keeps bytes of earlier frames.
- `i2c` is the sensor's register bus. With `None`, the backend still declares
  its settings, and a request is still accepted, but its transaction writes
  nothing and concludes `Failed`.
- `Genx320::new` refuses with `WouldBlock` when 4 control threads of dropped
  backends are still blocked in this process (`ABANDONED_WORKERS`).

The device paths, permissions and heaps are in
[Linux live capture](../platforms/linux-live.md).

`Options` holds the backend's own limits:

| Field | Default | Meaning |
|---|---|---|
| `stream`, `boot` | 1, 1 | The identity of the first boot. A restart adds 1 to `boot`. |
| `max_packet` | 65 536 | The largest packet in bytes, CRC included. A frame larger than this is split into several packets. |
| `silence` | 500 ms | No frame for this long while streaming means the device is gone. |
| `startup` | 5 s | The same before the first frame of a boot. |
| `inject` | none | Planted faults, for tests of the ledger. |

## Preflight: read the declaration

`backend.contract()` returns the backend's declaration, a `BackendContract`.
Read it before you start: what it does not declare, the backend does not do.

| Part | GenX320 |
|---|---|
| `identity.sensor` | `GenX320`, with the receiver's serial and versions when it can read them |
| `acquisition` | format `EVT21`, boundary `SensorWords`, preservation `ByteExact`: packets carry the sensor's own words, unchanged |
| `configuration` | two facilities: `sensor.stc` and `sensor.stc_ms` |
| `observation.counters` | the four counters below, five with the receiver's counters |
| `observation.blind_spots` | four sentences on what the backend cannot see |

The counters are cumulative over a boot. When one rises, the readings ride as
evidence on the first packet of the frame concerned, or on a heartbeat when
that frame publishes nothing.

| Id | Counts | Unit |
|---|---|---|
| 1 `SEQUENCE_GAP` | Frames missing from the receiver's sequence numbers | frames |
| 2 `TIME_BASE_BREAKS` | Frames decoded from a cleared time base | frames |
| 3 `WITHHELD_BYTES` | Bytes received and not published that may be the sensor's | bytes |
| 4 `TIME_BASE_DOUBTS` | Frames decoded from a doubted time base | frames |
| 5 `RECEIVER_DISCARDS` | CSI-2 packets the receiver discarded (only with `with_receiver_from` or `with_receiver`) | packets |

A consumer that decodes the raw words keeps its decoder in step with these
counters through `unievent_backend::Follow`. The session's `Batcher` does it
for you.

The blind spots matter. The two you will meet first:

- Each frame withholds its own stopping word, counted in `WITHHELD_BYTES`. So
  a GenX320 stream never ends `Complete`. With clearing, its End record is
  uncertain by the bytes withheld: 8 bytes a frame for the stopping word, about
  12 bytes a frame on average in the recorded Pi runs of 2026-10-21. See
  [Completion](../concepts/completion.md).
- Receiver discards are not seen unless you attach the receiver's counters
  (`with_receiver_from(reader, snapshot)`, with a reading taken before the
  device streamed). Plain `with_receiver` leaves that boot's End uncertain.

## Request a change

`backend.control()` returns a handle that any thread can use, also while the
session polls the backend. `configure(facility, value)` takes the value in its
canonical encoding:

| Facility | Value | Meaning |
|---|---|---|
| `sensor.stc` | UTF-8 name: `off`, `stc_cut_trail`, `stc_keep_trail` or `trail` | The sensor's spatio-temporal contrast and trail filters |
| `sensor.stc_ms` | `u32`, little-endian, 1 to 100 | The filter threshold in ms (10 before any request) |

`Ok(())` means **accepted**, not applied. A refusal writes nothing and
produces no Config record:

| Error | When |
|---|---|
| `ConfigError::Absent` | The backend declares no facility of that name |
| `ConfigError::Invalid` | The value is not one the facility takes |
| `ConfigError::Busy` | A transaction is under way, a request is waiting, or accepted requests are being replayed after a restart |
| `ConfigError::Ended` | The source is stopping or has ended |
| `ConfigError::HistoryFull` | The backend's retained accepted-request history is full; create a new backend |

## See what the change did

An accepted request runs as one **transaction** between two frames. When the
device hands its register bus over, as the V4L2 device does, the transaction
runs on the backend's control thread while frames keep flowing. The transaction reads
the target registers, writes the sequence, then reads every target back. It
concludes in exactly one Config record, before End.

The record's `outcome` claims only what the readback shows:

| Outcome | Readback |
|---|---|
| `Committed` | Every target reads its new value |
| `PartiallyApplied` | Some targets read new and some previous, or a target reads a value nobody asked for |
| `Failed` | Every target reads its previous value, or nothing was written |
| `EffectiveUnknown` | A target could not be read back, and no partial change was seen |

`effective` holds the targets as read back (register and value, 6 bytes each).
`confidence` is `Exact` when every target was read, `Bounded` when one was
not, and `Unknown` with `EffectiveUnknown`. Nothing is ever rolled back. A
transaction still on the bus after 1 s (`TX_TIMEOUT`) concludes
`EffectiveUnknown`.

Every packet says which configuration it was acquired under, in its `config`
field:

- `Transition(t)` while transaction `t` runs, and at the start of a boot
  (`Transition(0)`: nothing is confirmed yet).
- `Confirmed(t)` from the Config record of transaction `t` on, when the
  transaction left a known state: `Committed`, or `Failed` with an `Exact`
  readback.

`Delivery::values` gives the effective values in force, when the lane holds
the Config record they came from.

## Disconnects and restarts

A device read that fails with `ENODEV`, `ENXIO`, `EIO` or `ESHUTDOWN`, or no
frame for `silence`, ends the source: the backend publishes every frame it
took, concludes any transaction, and sends End with an uncertain tail. Any
other device error fails the boot: the poll returns the error and requests are
refused until a restart.

A supervised session restarts the source (see
[Unattended operation](unattended.md)). The restart is a new **boot**: its
seqs start again at 1, its decoder and accounting are fresh, and the
configuration is unconfirmed again, because the sensor forgets its registers
between streams. The backend preserves accepted requests and replays them in
acceptance order at each restart. While replay is in progress, new requests
return `Busy`.

Between two boots the lane receives one `Item::Lost { by: LostBy::Source }`:
the session cannot know what the lost boot published after its last admitted
packet. `Genx320::boot_accounts()` keeps the decoder and accounting of each of
the latest 64 boots, so each boot gets its own loss ledger.

## Full example

The example cuts the repository's GenX320 recording into frames, one every
2 ms. The fake device declares what the real one declares: cleared buffers,
and zero bytes where nothing was written. It vanishes after 30 frames, like an
unplugged camera, and comes back at the restart.

Source: `docs/examples/src/live_camera_1.rs`

```rust,ignore
{{#include ../../examples/src/live_camera_1.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin live_camera_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output** (the seqs around each transaction depend on timing):

```text
sensor:      GenX320, format EVT21, SensorWords, ByteExact
facilities:  ["sensor.stc", "sensor.stc_ms"]
counters:    [1, 2, 3, 4]
blind spots: 4
request sensor.bias_diff:        Err(Absent)
request sensor.stc = median:     Err(Invalid)
request sensor.stc = stc_cut_trail: Ok(())
request sensor.stc_ms = 20:      Err(Busy)
boot 1:      first seq 1
  config:    Transition(0) from seq 1
  config:    Transition(1) from seq 2
  config:    Confirmed(1) from seq 4
  Config:    Committed, Exact, 30 effective bytes
  End:       Uncertain(Count { unit: Bytes, lo: 0, hi: None })
lost:        seqs 34 to 34, by Source
boot 2:      first seq 35
  config:    Transition(0) from seq 35
  config:    Transition(1) from seq 36
  request sensor.stc = stc_cut_trail: Err(Busy)
  config:    Confirmed(1) from seq 38
  Config:    Committed, Exact, 30 effective bytes
  End:       Uncertain(Count { unit: Bytes, lo: 0, hi: Some(40) })
lane ended:  SourceEnded
health:      restarts 1, source lost 1, tail Uncertain { last_committed: 41 }
boot 1 ledger: 30 frames, events lost at least 5, upper bound Some(5), source error: none
boot 2 ledger: 5 frames, events lost at least 5, upper bound Some(5), source error: none
```

Read it from the top:

- The four requests: an undeclared facility is `Absent`, an unknown mode is
  `Invalid`, `stc_cut_trail` is accepted, and the threshold request right
  after it is `Busy`, because the first one has not concluded.
- Seq 1 is the Clock record, under `Transition(0)`. The first frames were
  acquired while transaction 1 ran, so they carry `Transition(1)`. Then comes
  the Config record: `Committed`, `Exact`, 5 registers in 30 bytes. It and
  every packet after it carry `Confirmed(1)`. How many frames fall inside the
  transaction depends on timing, so these seqs can differ from run to run.
- The device vanished after 30 frames. End is uncertain with no upper bound.
- The source loss between the two boots. Boot 2 starts unconfirmed. The
  backend replays the accepted request automatically. The example's manual
  re-request returns `Err(Busy)` because replay is already in progress.
- After `stop`, End is uncertain by at most 40 bytes: the stopping words of
  the 5 frames boot 2 took.
- Each boot's ledger names 5 events lost: the recording's first words come
  before its first TIME_HIGH word, and both boots start at the first frame.

## On the real sensor

The same transaction code (`tx::apply_on`) ran on a GenX320 on a Raspberry Pi 5
over I2C on 2026-10-21, in the clearing proof. It switched
the filter between `off` and `trail` 100 times, 20 times in each of five
200,000-frame segments under memory pressure. Each switch printed a line like:

```text
phase 1: filter trail -> Committed None
```

All 100 concluded `Committed` with no error.
