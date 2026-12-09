# Adding a backend

A backend turns a data source into contract packets: a camera, a recording,
a generator. This page says what a new backend must implement, what it must
declare, and how it earns that declaration: by passing the source harness
against a truth it cannot influence.

The interface and the harness are in `unievent-backend`. Three backends use
them and serve as models:

| Backend | Crate | Its truth for the harness |
|---|---|---|
| Synthetic generator | `unievent-backend-synthetic` | `GroundTruth`, computed from the generator's options and seed |
| File replay | `unievent-backend-replay` | `FileTruth`, the recording's bytes and the ticks a fresh decoder finds in them |
| GenX320 sensor | `unievent-backend-genx320` | the frames of its fake device, counted at the harness's own adapter |

## The interface

```rust,ignore
pub trait Backend<'d> {
    fn contract(&self) -> BackendContract<'d>;
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>>;
    fn control(&self) -> Arc<dyn Control>;
    fn stop(&mut self);
    fn finished(&self) -> bool { false }
    fn restart(&mut self) -> io::Result<()>;
}
```

| Method | What it must do |
|---|---|
| `contract` | Return the declaration of the current boot. Every packet carries its digest. |
| `poll` | Return the next packet (`Poll::Packet`), or `Poll::Pending` once `deadline` has passed, or `Poll::Ended` after End, on every later poll too. The packet borrows the backend until the next call. An error is a source failure: nothing more is published in this boot. |
| `control` | Return a handle that takes configuration requests from any thread. A source with nothing to configure returns `NoControl`, which refuses every request with `ConfigError::Absent`. |
| `stop` | Stop in order: publish everything already read, conclude every accepted transaction, then End. |
| `finished` | Whether a finite stimulus is naturally exhausted. After `Poll::Ended`, supervision treats a finished source as terminal even when its End reports uncertainty. The default returns `false`. |
| `restart` | Start a new boot, with a new `BootId` and seqs from 1. |

## The declaration

`BackendContract` is what the source says about itself. Admission checks
every packet against it, and the harness checks the declaration itself:

- the sensor and the format are named;
- counter ids and aux channel ids are unique and never 0;
- each counter has a registered cause code (the shared range or a backend-local code starting at `0x8000`), a width of 1 to 64 bits and a name;
- facility names are unique;
- a lateness bound needs a clock (`tick_hz` not 0);
- `max_packet` holds the smallest packet, 84 bytes (the fixed header and
  the CRC).

Declare only what the source really has. A facility appears in
`configuration` only if the device has it. A request to any other name must
return `ConfigError::Absent`, and the harness checks that. Name what the
source cannot see in `observation.blind_spots`, in words.

## The counting hook

The harness must know how much the source read without trusting the
source's packets. A backend therefore reports each read of its stimulus
(bytes, frames, windows) through a `Tap` before it publishes the data:

```rust,ignore
self.tap.read(bytes_read)?;
```

The count belongs to the harness's `Meter`. A backend can raise it, never
lower or set it. The meter can also fail one chosen read, which is how the
harness injects read failures.

A source with a device layer (a V4L2 device, a fake device) must not report
its own reads. It takes its frames through the `Stimulus` trait, and the
harness puts a `Counted` adapter between the device and the backend. The
adapter counts each unit's bytes as the device hands it across. The backend
reaches the device's other operations (registers, restart) only through
`Controls`, which cannot take a frame. Acquisition is then counted where it
happens, whatever the backend reports.

## The truth

A truth implements one method:

```rust,ignore
fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String>;
```

Given how many units the meter counted (`None` for a run that ended on its
own) and the configuration requests the source accepted, it returns what the
run must carry: the bytes from byte 0, the event ticks in them, the decoded
events, every Config record's outcome and value, the last reading of each
counter, and how many bytes the source may withhold.

The truth must be independent. Compute it from the source's options and
the harness's ledger, never from the packets of the run. A truth that reads
the run's own records would agree with any bug.

## What certification checks

Use `harness::certify_process(plan, ProcessJob::new(command, input))` for
every certification. `command` launches a fresh executable in
an explicit worker mode; `input` holds serialized bytes needed to reconstruct
the backend and its truth. The worker dispatch calls `certify_worker(job)`
before opening a device. Inside that job, `Checker::check(make, &truth)`
builds a fresh backend around a given `Tap`. It checks:

- **The declaration**, as above, and a request to an undeclared facility.
- **Every packet**: it validates, is admitted as published, fits
  `max_packet` as a frame, decodes back to itself, and is admitted again from
  the frame with the same verdict and no loss.
- **Deadlines**: each poll returns within 100 ms (`SLACK`) of its deadline,
  and the whole certification ends within `Plan::budget`.
- **End**: the last packet is End committing every seq before it.
  `Expected` can specify an exact expected tail through its `tail` field;
  the default is `Complete` with no withheld bytes, or an uncertain byte
  count containing `withheld`. After End the source polls `Ended` three
  times: once more, after the plan's requests (each refused), and after a
  stop.
- **Against the truth**: payload bytes placed at their source offsets,
  ticks inside each packet's span, decoded events, Config records, counters.
- **Transport faults**, one per run, at every position: a frame lost, two
  frames swapped, a frame cut in half. Admission's verdicts must match the
  prediction.
- **Orderly stops** after 1, n/3 and 2n/3 packets, each followed by a
  restart that must run like a fresh source.
- **Read failures** at every count the uninterrupted run passed. The source
  must fail the poll, publish nothing more in that boot, refuse requests,
  and restart into a new boot. A stale frame of the old boot must then be
  refused.
- **Configuration cases** from `Plan::configs`, each alone and with a stop
  right after it or 8 packets later.

It returns the first defect it finds as an `Err(String)` and never panics on
a defect. The defaults (`Plan::default()`) are: no configuration cases, stop
after 65,536 packets, 1 s of silence before a stop, 32 packets to settle
after a stop, 20 ms per poll, 600 s in all.

`certify_process` includes process startup in `Plan::budget`. At the
deadline it kills the child, waits for it, and returns an error containing
`timed out`. The worker exits after sending its result, so a blocked backend
thread cannot outlive that child. Stdin and stdout belong to the harness
protocol; use stderr for diagnostics. The worker must not launch detached
descendant processes: the parent terminates and reaps its direct child.

The closure API `harness::certify(plan, job)` has been removed. To migrate
a caller, serialize its job inputs and reconstruct the backend and truth
inside the worker executable. The conformance and GenX320 certification
tests use this process boundary, including the ignored live-device test.
There is no public in-thread certification entry.

## Example: a minimal backend, its truth, and a planted defect

This backend publishes a 1,000-byte buffer in 64-byte `RawPacket`s, each
with its source offset, then End. It has no clock, no counters and nothing
to configure. Its truth is the buffer itself. The program certifies it,
then certifies a copy that flips one bit of the third chunk. Each trial
launches this executable with `--certify-worker`. Its input is a one-byte
defect flag followed by the buffer; the worker reconstructs the backend and
truth from those bytes. No backend or device is opened in the parent.

Source: `docs/examples/src/backend_1.rs`

```rust,ignore
{{#include ../../examples/src/backend_1.rs}}
```

Three details matter:

- **The packet borrows a frame.** The source offset is an extension whose
  body lives on the stack. `framed` encodes the packet into the backend's own
  frame buffer and returns the packet read back from it, so the packet can
  outlive that local.
- **The tap comes first.** The bytes are reported before they are
  published. When the report fails, the boot fails, and every later poll
  returns the error until `restart`.
- **The truth never looks at the run.** It knows only the buffer and the
  count the meter reports.

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin backend_1
```

**Output:**

```text
honest backend: Ok(Report { packets: 17, faults: 68, verdicts: 1757, pending: 0 })
planted defect: Err(Protocol("uninterrupted run: payload bytes differ from the truth at byte 128"))
```

The honest run published 17 packets: 16 chunks (15 of 64 bytes and one of
40) and End. Its 68 fault runs are:

- 50 transport faults: 17 frames lost, 16 pairs swapped, 17 frames cut;
- 3 orderly stops, after 1, 5 and 11 packets;
- 15 read failures, one past each chunk boundary the run reached before
  its last byte.

The planted defect fails at once, on the uninterrupted run. Byte 128 is the
first byte of the third chunk.

## Adding the backend to the gate

Certification counts only when it runs in the gate. For a new backend:

1. **A certification test.** In `crates/unievent-conformance/tests/`, add a
   `today_*` test that certifies the backend and asserts a complete report.
   `source_harness.rs` does this for the synthetic and replay sources,
   requiring at least 50 packets and more than three fault runs per packet.
2. **Planted defects.** Add `plant_*` tests: copies of the backend with one
   defect each, which the harness must refuse with a named error. The
   synthetic source has its defects built in (`Faults::lie`, for example
   `Lie::Payload`). `source_harness.rs` also wraps a correct backend in a
   `Twisted` adapter that bends one behaviour: a poll that blocks, a stop
   that drops read data, a source that publishes after End.
3. **Mutation entries.** Give every new `plant_*` and `today_*` test at
   least one entry in `MUTATIONS.toml`. For the `today_*` test, plant the
   defect in the backend's code, never in its truth or fake device: the gate
   refuses entries in `src/truth.rs` and `src/fake.rs`.
4. **The hardware tests.** For a real device, add `#[ignore]`d tests that
   certify it on the device, as the GenX320's `live_harness` does, and run
   them on the device ([The test gate](test-gate.md#4-the-hardware-run)).

## Limits of the harness

- **Replay's truth reads EVT 2.1 only.** `Replay::open_raw` replays EVT 2,
  EVT 2.1 and EVT 3, but `FileTruth` finds ticks with an EVT 2.1 decoder, 8
  bytes at a time. The harness certifies replay on EVT 2.1 recordings only.
  EVT 2 and EVT 3 replay have tests of their own, outside the harness.
- **The harness sees what the source publishes.** A backend that reads
  around its tap is caught only by what it then publishes. Use the
  `Counted` adapter wherever a device layer exists.
- **Workers must keep their work inside the child.** The parent kills and
  reaps its direct child. A worker that detaches another process would move
  work outside that boundary. Construct devices and backends only after
  entering the worker dispatch; serialize inputs rather than live handles.
- **Process lifecycle coverage is Linux.** The process API uses portable
  `std::process` calls, but runtime kill-and-wait behaviour on Windows and
  macOS remains unverified.
