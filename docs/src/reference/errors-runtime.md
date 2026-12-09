# Runtime errors

This page lists the errors and end states of live sources and the session
runtime: configuration requests, session budgets, receiving from a lane, the
end of a stream, and packets that break the contract. File reader errors are on
[Reader errors](errors-readers.md); archive and codec errors are on
[Storage errors](errors-storage.md).

Two ideas run through the page:

- A **refusal** happens before anything changes. A refused configuration
  request writes nothing; a refused lane is never created; a refused packet
  leaves admission's state as it was.
- An **outcome** is reported after the fact, in the stream itself: a Config
  record says how a transaction ended, an `Item::Lost` says which packets a
  lane missed, and the session's `Tail` says whether the end of the stream is
  known.

| Type | Crate | Returned by |
|---|---|---|
| `ConfigError` | `unievent-backend` | `Control::configure` |
| `ConfigOutcome` | `unievent-contract` | the `outcome` of a Config record |
| `Refused` | `unievent-session` | `Builder::new`, `Builder::subscribe`, `Builder::record`, `Builder::spare`, `Session::subscribe` |
| `RecvError` | `unievent-session` | `Subscription::recv` |
| `Item::Lost`, `Item::Uncertain`, `Item::Ended(Reason)` | `unievent-session` | what `recv` delivers |
| `Tail` (session) | `unievent-session` | `Health::tail`, `Health::stored`, `LaneHealth::tail` |
| `StillRunning` | `unievent-session` | `Session::finish` |
| `WireError` | `unievent-contract` | `Packet::decode`, `Packet::encode`, `Packet::validate` |
| `Violation` | `unievent-contract` | `Admission::admit`, inside `Verdict::Refused` |
| `Unreachable` | `unievent-contract` | `Admission::resume` |
| `io::Error` | std | `Backend::poll`, `Backend::restart`, backend constructors |

## Configuration requests

`Control::configure(facility, value)` asks a running source to change one
declared facility. `Ok(())` means the request was **accepted**. It does not mean
the change is in effect. The source runs the change later as one transaction
and publishes a Config record that says how it ended.

### ConfigError: the request was refused

Nothing was written and no Config record follows.

| Variant | When |
|---|---|
| `Absent` | The source declares no facility of that name. A source with no facilities at all (the replay backend, `NoControl`) refuses every request this way |
| `Invalid` | The value is not a valid encoding for the facility, or is out of its range |
| `Busy` | Another request is pending or under way. One transaction at a time |
| `HistoryFull` | The source's accepted configuration history is full (GenX320: 1,024 entries, including failed and pending requests). Create a new backend to reset it |
| `Ended` | The source is stopping, has ended, or has failed, so the change could not conclude before End |

The GenX320 and synthetic backends check in that order: name, then value, then
ended, then busy. So an invalid value is reported `Invalid` even after the
source ended. The GenX320 backend also answers `Busy` while a transaction that
timed out on the bus has not returned. Its facilities are `sensor.stc` (the
UTF-8 name of a mode) and `sensor.stc_ms` (a u32 little-endian, 1 to 100); see
[Configuration](configuration.md#what-a-running-backend-can-change).

### ConfigOutcome: how an accepted request ended

The Config record carries four value sets (`requested`, `validated`,
`attempted`, `effective`), an `outcome` and a `confidence`. Its `config`
reference names the transaction and the state it leaves: `Confirmed(t)` or
`Transition(t)`.

| Outcome | Meaning | Leaves the configuration |
|---|---|---|
| `Committed` | The change is in effect | confirmed |
| `PartiallyApplied` | Part of the change stayed in effect and was not rolled back | unconfirmed |
| `Failed` | The change is not in effect: refused by the device, or rolled back | confirmed only when the effective values were read back, or nothing was written and the state before was confirmed |
| `EffectiveUnknown` | The effective state could not be read back. `effective` is empty and `confidence` is `Unknown` | unconfirmed |

Data acquired while a transaction runs carry `Transition(t)`. On the GenX320:

- an accepted request still waiting when the source ends concludes `Failed`
  with nothing written;
- a transaction still on the bus after `TX_TIMEOUT` (1 s) concludes
  `EffectiveUnknown`;
- a request that cannot reach the control thread concludes `Failed`, nothing
  written.

### Example: refusal versus outcome

```rust,ignore
{{#include ../../examples/src/errors_runtime_1.rs}}
```

Source: `docs/examples/src/errors_runtime_1.rs`. It uses the synthetic backend,
whose one facility is `rate` (events per window, 1 to 100,000, as a u32
little-endian). The fault option `Faults::config` plants the outcome of every
rate change. Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin errors_runtime_1
```

Output:

```text
1. Requests refused before anything is written (ConfigError):
  facility "gain":          Err(Absent)
  rate as 2 bytes:          Err(Invalid)
  rate 0:                   Err(Invalid)
  rate 200000:              Err(Invalid)
  rate 8:                   Ok(())
  rate 9, while 8 pending:  Err(Busy)
2. Accepted requests and how their transactions concluded:
  rate 40 -> 8, committed:
  Config record: outcome Committed, confidence Exact, requested 8, effective Some(8), leaves Confirmed(2)
  packets acquired during the attempt (marked Transition(2)): 6
  after stop(): rate 9:     Err(Ended)
  rate 40 -> 8, planted Failed: request Ok(())
  Config record: outcome Failed, confidence Bounded, requested 8, effective Some(40), leaves Confirmed(2)
  packets acquired during the attempt (marked Transition(2)): 6
  rate 40 -> 8, planted PartiallyApplied: request Ok(())
  Config record: outcome PartiallyApplied, confidence Bounded, requested 8, effective Some(24), leaves Transition(2)
  packets acquired during the attempt (marked Transition(2)): 6
  rate 40 -> 8, planted EffectiveUnknown: request Ok(())
  Config record: outcome EffectiveUnknown, confidence Unknown, requested 8, effective None, leaves Transition(2)
  packets acquired during the attempt (marked Transition(2)): 6
3. Session budgets refused before the session starts (Refused):
  reserve 0:                Some(Budget)
  slot_bytes > max_bytes:   Some(Budget)
  lane with 0 credits:      Some(Budget)
  lane with control 1:      Some(Budget)
  lane of 40 + 8 slots:     "accepted"
  second lane of 16 + 8:    Some(Reserve)
```

Every planted outcome was accepted with `Ok(())`. Only the Config record tells
them apart. The planted `Failed` writes nothing (its `attempted` set is empty),
so it leaves the configuration that was confirmed before it confirmed:
`Confirmed(2)`, with the old rate 40 in effect. The `PartiallyApplied` record shows a requested value of 8 and an
effective value of 24: the request and the device disagree, and the record
says so.

## Session budgets: Refused

`Refused` comes from building a session or adding a lane. Nothing is created.

| Variant | When |
|---|---|
| `Budget` | `Builder::new`: `reserve` is 0, `slots` is not above `reserve`, `slots` is above `usize::MAX / 4`, `max_bytes` is 0, or `slot_bytes` is above `max_bytes`. A lane: 0 data credits, fewer than 2 control credits, or a sum that overflows |
| `Reserve` | The data and control credits of every lane, plus the spare slots and the reserve, would exceed `slots`. On a running session (`Session::subscribe`): the spare slots set aside with `Builder::spare` are taken |

In the example, a 64-slot session with the default reserve of 8 takes one lane
of 40 + 8 credits (56 slots in all) and refuses a second lane of 16 + 8.

## Receiving from a lane

`Subscription::recv(timeout)` returns an `Item` or a `RecvError`:

| RecvError | When |
|---|---|
| `Timeout` | Nothing arrived by the timeout. Call again |
| `Closed` | The lane's `Ended` item was already received. Nothing more will come |

`RecvError`, `ConfigError` and `Refused` are `#[non_exhaustive]`: keep a
wildcard arm. Treat an unknown `RecvError` as closed and an unknown
`ConfigError` as a refused request.

A lane delivers every seq of the stream in order, each as exactly one of:

| Item | Meaning |
|---|---|
| `Packet(Delivery)` | The packet itself |
| `Lost { first, last, by }` | Seqs `first..=last` are missing here. `by: Source` means admission saw them missing, before the session, for every lane. `by: Lane` means this lane missed them: its policy dropped them, or it ended |
| `Skipped { first, last, lost }` | Positions `first..=last` were omitted by this lane; `lost` counts only records whose information was missed. The remaining positions were superseded cumulative progress (a watermark or counter reading that a later record covers) |
| `Uncertain { after }` | Seqs after `after` (the last one received) are not accounted: capture stopped answering before handing them over, or the lane ended on its own. `Ended` follows |
| `Ended(Reason)` | The last item |

### Reason

| Reason | Meaning |
|---|---|
| `SourceEnded` | The source published End. Whether the stream is complete is in End's tail and the session's `Tail`, not here |
| `SourceFailed(String)` | The source failed (its poll returned an error) or stopped answering. The tail is uncertain |
| `Stopped` | The session was stopped and the source did not publish End within `Config::drain` (default 1 s) |
| `ControlOverflow` | A `Required` or recorder lane would have held more control records and source losses than its `control` budget. Non-recorder dropping lanes omit the excess with counted omissions and stay open |
| `Full` | A `Policy::Required { fail: true }` lane ran out of data credit |
| `BranchFailed(String)` | The recorder branch consuming the lane failed, for example on a write error |
| `CapturePanicked(String)` | The capture thread panicked. The tail is uncertain |
| `CaptureSilent` | The capture thread stopped beating for `Config::dead` (default 2 s), or, in a supervised session, past `give_up_after` (default 10 x `dead`). The tail is uncertain |
| `Dropped` | The subscription was dropped |

`Subscription::cause()` and `LaneHealth::cause` give the lane's own end
(`ControlOverflow`, `Full`, `BranchFailed`, `Dropped`) even when the watchdog's
terminal record was published first.

### Tail: is the end of the stream known?

`Health` keeps three completions apart, each a session `Tail`:

| Field | `Complete { last }` only when |
|---|---|
| `Health::tail` (source) | The End record said complete, nothing before it was lost, and no source byte gap or overlap was recorded |
| `Health::stored` | That, and every packet before End was admitted and stored |
| `LaneHealth::tail` (delivered) | The consumer received the End of a stored, [complete](../concepts/completion.md#complete) stream and the lane missed nothing. For a recorder's lane, only once the recorder wrote every packet and closed |

Otherwise the tail is `Uncertain { last_committed }`: anything after that seq
may be lost. `Running` means no end yet. The contract's End record has its own
`Tail`: `Complete`, or `Uncertain(Count)` with a bound on what may be missing.

A normal nonempty GenX320 capture ends with an uncertain tail when bytes were
withheld. `Complete` is possible only when no bytes were withheld and no other
uncertainty condition applies.

### Example: a gap, a terminal suffix and a lane that ends Full

```rust,ignore
{{#include ../../examples/src/errors_runtime_2.rs}}
```

Source: `docs/examples/src/errors_runtime_2.rs`.

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin errors_runtime_2
```

Output:

```text
1. Gap: a DropNewest lane with 2 data credits, read only after the source ended
    health: source tail Complete { last: 43 }, stored Complete { last: 43 }, source_lost 0, refused 0
    lane:   delivered 0, lost 34, tail Uncertain { last_committed: 0 }, cause None
    packets seq 1..=4
    Skipped { first: 5, last: 41, lost: 34 }
    packets seq 42..=44
    Ended(SourceEnded)
    a further recv: Some(Closed)
2. Terminal suffix: the source's 4th window read fails
    packets seq 1..=22
    Uncertain { after: 22 }
    Ended(SourceFailed("injected read failure"))
    a further recv: Some(Closed)
    health: source tail Uncertain { last_committed: 22 }, stored Uncertain { last_committed: 22 }, source_lost 0, refused 0
    lane:   delivered 18, lost 0, tail Uncertain { last_committed: 22 }, cause None
3. A Required { fail: true } lane with 2 data credits, read only after the source ended
    health: source tail Complete { last: 43 }, stored Complete { last: 43 }, source_lost 0, refused 0
    lane:   delivered 0, lost 40, tail Uncertain { last_committed: 0 }, cause Some(Full)
    packets seq 1..=4
    Lost { first: 5, last: 5, by: Lane }
    Uncertain { after: 5 }
    Ended(Full)
    a further recv: Some(Closed)
```

How to read it:

- **A gap** (case 1) is a hole with known edges. The lane missed seqs 5 to 41,
  said so in place as `Skipped`, and went on to receive the End record. The
  source and the storage are complete. Only this lane is not. Its `delivered 0`
  is read before the consumer took anything; the 2 data credits are the Trigger
  and Aux packets 3 and 4, which waited in the queue. The range 5 to 41 also
  holds positions of superseded cumulative progress (watermarks and counter
  readings that a newer record covers). `lost: 34` counts only the records
  whose information was missed; the remaining positions were progress a later
  record already says.
- **A terminal suffix** (case 2) is a hole with no far edge. The source failed
  after seq 22, so nobody knows what it would have sent. The lane got
  everything that was published and ended with an `Uncertain { after: 22 }` item
  before `SourceFailed`: everything after seq 22 is unaccounted. `delivered 18`
  counts only data records; the 4 control records (Clock, Config, two Progress
  records) do not contribute. The uncertain tails in `Health` carry the same
  message. Check the `Reason` and the tail, not only for an `Uncertain` item.
- **A required lane** (case 3) ends instead of skipping data. It reports the
  first packet it could not take as lost, then everything after it as an
  uncertain suffix, and ends `Full`. The source was complete; the lane's
  consumer was too slow.

## Finishing a session: StillRunning

`Session::finish(timeout)` waits for the capture thread, every recorder branch
and the watchdog to end. If they have not ended by `timeout`, it returns
`StillRunning(Health)` with a health snapshot, and the threads run on detached.
`Session::stop()` asks the source to stop in order first; it has
`Config::drain` to publish End.

## Packets that break the contract

These errors concern single packets on the wire and the rules between packets.
The byte layout is in [Contract wire format](formats/contract-wire.md).

### WireError

| Variant | When |
|---|---|
| `TooShort { needed }` | The buffer is shorter than `needed` bytes |
| `BadMagic` | The first four bytes are not the packet magic |
| `UnknownVersion(v)` | A wire version this reader does not implement. It never guesses |
| `HeaderLen` | `header_len` is not a multiple of 8, runs past the buffer, or disagrees with the counters and extensions |
| `PayloadLen` | `payload_len` disagrees with the buffer or with the payload kind's layout |
| `CounterCount` | The counter entries run past the buffer |
| `Crc { stored, computed }` | The CRC-32C trailer does not match the bytes it covers |
| `UnknownCritical(kind)` | A critical extension this reader does not know |
| `BadField(name)` | A field holds a value v1 does not define, a reserved byte is not zero, or two fields contradict each other. A counter reading with cause 0 is `BadField("evidence")` |

### Violation and Verdict

`Admission::admit(&packet)` returns `Verdict::Admitted { lost, bytes }` or
`Verdict::Refused(Violation)`. A refused packet changes nothing, and its seq
counts as lost to the admitted stream.

`Admitted { lost: Some((first, last)) }` is **not** an error. It says seqs
`first..=last` are missing just before this packet: a loss witness, which the
session turns into `Item::Lost { by: Source }`. `bytes` is the same loss
measured by the packets' source byte offsets; the two describe one loss and are
never added.

| Violation | When |
|---|---|
| `Invalid(WireError)` | The packet breaks a single-packet rule (`Packet::validate`) |
| `Source` | Another stream or boot than the declaration's |
| `Contract` | A declaration digest other than the one the host links, a counter reading whose id, cause or unit the declaration does not give, or an Aux channel it does not declare |
| `CrcCoverage` | CRC coverage other than the declaration's for that kind of packet |
| `Behind` | A seq at or below the last admitted: repeated or reordered. Only a bare heartbeat may repeat the last seq |
| `ClockEpoch` | A clock epoch going back or opened twice, a tick rate changed inside an epoch, or more Clock records assumed than the lost seqs can hold |
| `Transaction` | A configuration reference out of transaction order, or against an outcome already concluded |
| `Watermark` | A watermark the declaration does not allow, a watermark moving back, data below a published watermark, or a raw or Aux packet without a tick span from a source that declares a lateness bound |
| `End` | A packet after End, or an End committing less than was admitted |

The session counts refused packets in `Health::refused`.

### Unreachable

`Admission::resume(state, shed, lost, bare)` continues admission from a state a
recorder stored after it shed records (see [Replay](../guides/replay.md)). It
refuses a state that no sequence of packets could have reached:

| Variant | When |
|---|---|
| `Seq` | The seq goes back, or no seq passed and something other than the transaction moved |
| `Shed` | More seqs passed than the shed records (less the bare heartbeats) could own, or more bare heartbeats than records shed |
| `Epoch` | The epoch goes back, more epochs opened than seqs passed, or the tick rate changed or the watermark fell inside one epoch |
| `Transaction` | The transaction goes back, needs more conclusions than the passed seqs can hold, or a concluded one changes its outcome |
| `Bytes` | The furthest source byte goes back |
| `End` | `ended` cleared, set with no shed packet, or anything moving after End |

These checks are necessary conditions, not proof: a state that passes is one
no rule excludes.

### Example: decode, admission and resume

```rust,ignore
{{#include ../../examples/src/errors_runtime_3.rs}}
```

Source: `docs/examples/src/errors_runtime_3.rs`.

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin errors_runtime_3
```

Output:

```text
16 packets: 1:Clock 2:Config 3:Trigger 4:Aux 5:RawPacket 6:RawPacket 7:Decoded 8:Decoded 9:Trigger 10:Aux 11:RawPacket 12:RawPacket 13:Decoded 14:Decoded 15:Progress 16:End
1. Packet::decode on damaged bytes (WireError):
  first 40 bytes only          TooShort { needed: 84 }, code 0x0101
  magic byte changed           BadMagic, code 0x0102
  version 9                    UnknownVersion(9), code 0x0103
  payload byte changed         Crc { stored: 2941567940, computed: 3170261939 }, code 0x0107
  undamaged                    Ok(seq 7)
2. Admission against the declaration and the packets before it:
  seq 1 Clock      Admitted { lost: None, bytes: None }
  seq 2 Config     Admitted { lost: None, bytes: None }
  seq 3 Trigger    Admitted { lost: None, bytes: None }
  seq 3 again          Refused(Behind), code 0x0204
  seq 4 from boot 7    Refused(Source), code 0x0201
  seq 4 other digest   Refused(Contract), code 0x0202
  seq 7 (seqs 4..=6 never arrive) Admitted { lost: Some((4, 6)), bytes: None }
3. Admission::resume from a stored state (Unreachable):
  seq goes back:                       Some(Seq)
  3 seqs passed, 0 records shed:       Some(Shed)
  3 seqs passed, 3 records shed:       Ok(10)
```

The codes are the numbers an archive stores beside a refused frame; see
[Cause codes](cause-codes.md#refusal-codes-in-the-archive).

## Source failures: io::Error

`Backend::poll` returns `io::Result`. An error is a **source failure**: the
source publishes nothing more in this boot, even if the transport works again,
until `restart`. The session ends its lanes `SourceFailed(message)`, or, when
supervised (`Builder::supervise`), restarts the source with backoff and keeps
the lanes open.

The GenX320 backend treats two kinds of device error differently:

- **Device loss**: an advance or register read failing with `ENODEV`, `ENXIO`,
  `EIO` or `ESHUTDOWN`, or no frame for `Options::silence` (default 500 ms;
  5 s before the first frame). The source **ends**: it publishes every frame it
  acquired, concludes any transaction, and publishes End with an uncertain
  tail. The lane sees `SourceEnded`.
- **Any other device error** fails the boot: this poll returns the error,
  later polls return `the source failed; restart it` (`BrokenPipe`), and
  requests are refused until `restart`. The lane sees `SourceFailed`.

Errors from the constructors:

| Constructor | Error |
|---|---|
| `Genx320::new` | `WouldBlock`: `abandoned control worker limit (4) reached; wait for blocked workers to return`. `InvalidInput`: `max_packet cannot hold one word`. Thread creation failures from the control worker or ledger keeper can also fail construction |
| `Synthetic::new` | `SyntheticError`: `window is at least 1 tick`, `rate is 1 to MAX_RATE`, `progress_every is at least 1`, `max_packet holds a packet of each kind (256 bytes)`, `drop_every is at least 1` |

`Backend::restart` on a GenX320 refuses (`TimedOut`) while a transaction is
still on the bus after `TX_TIMEOUT`: the device is not restarted under it.

## See also

- [Completion](../concepts/completion.md) for complete, clean and durable.
- [Live buffers](../concepts/live-buffers.md) for credits and lane policies.
- [Unattended operation](../guides/unattended.md) for supervision and restarts.
- [Cause codes](cause-codes.md) for the numbers behind counters and refusals.

The four former text-error entry points now return `SyntheticError`,
`RestoreError`, `harness::ProcessError`, and `csi2::ParseError`. Parent-side
certification I/O failures preserve `io::Error` through `Error::source()`.
The other three operations validate in-memory values and have no I/O source.
`LossLedger::try_restore_with_declarations` is the typed persistence API;
`restore_with_declarations` retains its legacy static-string adapter for
existing language bindings.
