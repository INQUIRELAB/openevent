# Completion: complete, uncertain, clean and durable

event-vision-sdk never says "nothing was lost" without evidence. When a stream
ends, several parts of the SDK each give a verdict, and each answers a
different question:

| Label | Where you read it | The question it answers |
|---|---|---|
| End record tail | `Record::End { tail, .. }` from the source | Does the source vouch that nothing is missing after its last packet? |
| Source tail | `Health::tail` | Did the session admit a complete End, with no packet or byte lost anywhere before it? |
| Stored tail | `Health::stored` | Did the session also store every packet, End included? |
| Lane tail | `LaneHealth::tail` | Did this consumer receive every packet, End included? |
| Clean | `LossLedger::is_clean()` | Did the loss ledger record no loss and no anomaly at all? |
| Ledger state | `LossLedger::state()` | Is the ledger clean, clean except declared, lossy but declared, or lossy? |
| Clean except declared | `LossLedger::is_clean_except_declared()` | Is every recorded loss declared by its producer, with zero events lost? |
| Declared | `LossLedger::is_declared()` | Is every recorded loss one its producer declared? |
| Writer durability | `Recorder::durability(ord)` | Did a sync after this record's write succeed? |
| Recovery coverage | `Recovery::durability` | Is every record a surviving sync acknowledgment covers in the file? |

"Complete" is about packets and sequence numbers. "Clean" is about events.
"Durable" is about bytes on storage. This page defines each one. The other
pages of this book link here instead of defining them again.

## Complete

### The End record

A source ends its stream with one `End` record:

```rust,ignore
Record::End { last_committed_seq: u64, tail: StreamTail }

pub enum StreamTail {     // unievent_contract::StreamTail, also exported as Tail
    Complete,
    Uncertain(Count),     // what may be missing after the last committed packet
}
```

`last_committed_seq` is the last packet the source handed to its transport.
`tail` says whether anything after it may be missing. Only the source writes
End. A source that dies writes nothing, so its stream has no End.

The count in `Uncertain` uses the native unit of the loss. The GenX320 backend
counts bytes, for example `Uncertain(Count { unit: Bytes, lo: 0, hi: Some(1592) })`.
A source that knows it dropped events earlier never says `Complete`. The
synthetic backend with planted drops ends `Uncertain(Count { unit: Events,
lo: 0, hi: Some(0) })`: its counter already reports the dropped events, and
End adds no further loss after the last packet.

### The session's three tails

The session runtime (`unievent-session`) turns what it admitted into three
verdicts. Each is a `unievent_session::Tail`:

```rust,ignore
pub enum Tail {
    Running,                               // no End yet, and the session has not ended
    Complete { last: u64 },                // the End record's last_committed_seq
    Uncertain { last_committed: u64 },     // anything after this seq may be lost
}
```

This is a different type from the End record's `StreamTail`.

**Source tail** (`Health::tail`) is `Complete` only when all of these hold:

- the session admitted an End record whose tail is `Complete`;
- End's `last_committed_seq` equals the seq of the last packet admitted
  before it;
- no seq was missing right before End, and the source did not end by failing;
- no sequence number was lost anywhere in the stream (`Health::source_lost`
  is 0);
- no source bytes were missing between packets and no byte range was counted
  twice (`Health::bytes_missing` and `Health::overlaps` are 0).

**Stored tail** (`Health::stored`) adds storage. It is `Complete` only when the
source tail is, End was stored, and every admitted packet was stored
(`Health::starved` and `Health::oversize` are 0).

**Lane tail** (`LaneHealth::tail`) adds delivery to one consumer. It is
`Complete` only when the stored tail is, the consumer received the End record,
and the lane lost nothing (`LaneHealth::lost` is 0). For a recorder's lane,
the recorder must also have written End and closed without an error. A lane
that has not ended reads `Running`.

So the three only get stricter: a complete lane implies complete storage, and
complete storage implies a complete source tail.

### What a lane receives at the end

A consumer reads `Item`s from its `Subscription`. These items tell it what it
missed and how its stream ended:

| Item | Meaning |
|---|---|
| `Lost { first, last, by }` | Seqs `first..=last` will never arrive. `by` is `Source` (missing before the session saw them) or `Lane` (this lane missed them) |
| `Skipped { first, last, lost }` | This lane passed over seqs `first..=last`. Only `lost` of them carried information it missed; the others were progress records that a later record replaced |
| `Uncertain { after }` | Every seq after `after` is unaccounted. Nothing more is delivered |
| `Ended(reason)` | Nothing follows. `reason` says why |

`Reason` is one of `SourceEnded`, `SourceFailed(..)`, `Stopped`,
`ControlOverflow`, `Full`, `BranchFailed(..)`, `CapturePanicked(..)`,
`CaptureSilent` or `Dropped`. A complete tail normally comes with
`SourceEnded`. See [Runtime errors](../reference/errors-runtime.md) for each
reason.

`LaneHealth::delivered` counts the data packets a lane received. Control
records (Clock, Config, Progress, End) are not counted.

### Example: a source that dropped events

Source: `docs/examples/src/completion_1.rs`. It runs the synthetic source
twice through a session.

- **Run 1.** The source drops every 10th generated event before its
  acquisition boundary and counts them in its `dropped` counter. Lane `keep`
  is read while the source runs. Lane `view` has 2 data credits and is read
  only after the source ended, so it runs out of credit.
- **Run 2.** Nothing is dropped, but every slot of owned storage holds at most
  256 bytes, and many packets are larger.

```rust,ignore
{{#include ../../examples/src/completion_1.rs}}
```

From the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin completion_1
```

Output:

```text
run 1: synthetic source, every 10th event dropped before the acquisition boundary
  source tail: Uncertain { last_committed: 145 }
  stored tail: Uncertain { last_committed: 145 }
  oversize packets: 0
  lane "keep": delivered=125 lost=0 tail=Uncertain { last_committed: 145 }
  lane "view": delivered=2 lost=123 tail=Uncertain { last_committed: 145 }
  End record tail: Some(Uncertain(Count { unit: Events, lo: 0, hi: Some(0) }))
  dropped-event counter: Some(96)
run 2: synthetic source, 256-byte slots
  source tail: Complete { last: 164 }
  stored tail: Uncertain { last_committed: 164 }
  oversize packets: 72
  lane "keep": delivered=72 lost=72 tail=Uncertain { last_committed: 164 }
  End record tail: Some(Complete), seqs the lane was told it lost: 72
```

Read it like this:

- In run 1 no packet was lost on the way: lane `keep` lost nothing. Yet every
  tail is `Uncertain`, because the source's End is. The counter says why: 96
  events were dropped (24 windows of 40 events, every 10th dropped). The
  session does not fold counter readings into its tails. Read the counters, or
  build a loss ledger, to learn about events.
- Lane `view` lost 123 records it had no credit for. One slow consumer never
  changes the source and storage tails for the others.
- In run 2 the source ends `Complete`. The session could not store 72 data
  packets larger than 256 bytes (`oversize`), so storage is `Uncertain`, and
  so is every lane. The lane was told of each one as `Lost`, and received the
  other 72 data packets.

### Example: a live source that cannot say complete

Source: `docs/examples/src/completion_2.rs`. It runs the GenX320 backend
offline, over its fake device. The device serves the EVT 2.1 words of the
repository's fixture
`crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw`, cut into
receiver frames of at most 128 words, and declares its buffers cleared, as a
real device does by default. Nothing is lost on the way.

```rust,ignore
{{#include ../../examples/src/completion_2.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin completion_2
```

Output:

```text
frames served: 199, RawPackets received: 199
source tail: Uncertain { last_committed: 200 }
stored tail: Uncertain { last_committed: 200 }
lane "keep": lost=0 tail=Uncertain { last_committed: 200 }
End record tail: Some(Uncertain(Count { unit: Bytes, lo: 0, hi: Some(1592) }))
capture ledger clean: false
capture ledger clean except declared: false
capture ledger declarations: [(process:1/branch:0/incident:1, StartupBoundary)]
capture ledger events lost: Count { unit: Events, lo: 5, hi: Some(5) }
{"records":[{"stage":"Capture","cause":"DeclaredStartupGap","frames":1,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":null},{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null}],"anomalies":[],"overlaps":[["process:1/branch:0/incident:1","process:1/branch:0/incident:2"]]}
```

- The lane lost nothing, yet every tail is `Uncertain`. The backend publishes
  each frame's words up to the first word that passes the end-of-frame test.
  It never publishes that word or anything after it, and it counts those bytes
  as possibly lost (see *withheld bytes* in the
  [Glossary](../appendix/glossary.md)). Here that is 8 bytes for each of the
  199 frames: 1,592 bytes. So End is `Uncertain` from 0 to 1,592 bytes.
- The capture ledger holds two records. `Capture / DeclaredStartupGap` is the
  boundary between the first two frames: the device does not vouch that no
  frame was lost before the second one, so an unknown number of events may be
  missing there. The backend declares that boundary (`StartupBoundary`).
  The acquisition begins at the first stamped event, so a declared startup
  boundary is a note: it counts no lost event, and the bound stops at 5.
  `Decode / BeforeTimeBase` is the 5 events the fixture holds before its first
  time word. Nobody declares those, so the ledger is not
  [clean except declared](#clean-except-declared).
- The ledger and the tails come from different places. The tails come from the
  packets. The ledger comes from the backend's own accounting, read with
  `Genx320::accounts()` after End (see
  [Loss ledger](loss-ledger.md#live-capture)).

## Clean

`LossLedger::is_clean()` is true only when the ledger holds no incident and no
anomaly. It is the strictest label. A full read of a RAW or DAT file is never
clean, because the reader records the end of the file as an `Io / Unknown`
loss with no upper bound (see
[Loss ledger](loss-ledger.md#example-the-ledger-of-a-raw-file)). A GenX320
capture of two frames or more is not clean either. The receiver does not
vouch for its first frames, so the ledger holds at least the startup
boundary.

Clean and complete are independent:

| | Tail complete | Tail uncertain |
|---|---|---|
| Ledger clean | Nothing lost, and the source says so | Nothing recorded, but the end is not proven |
| Ledger not clean | Packets whole, events lost or suspect | The usual live result. The GenX320 example above |

The CLI's `ledger_clean` and Python's `ledger_clean` are stricter than
`is_clean()`: each also needs a complete capture (source ended, lane complete,
source tail `Complete`).

## Clean except declared

`LossLedger::is_declared()` is true when the ledger holds no anomaly and
every incident in it carries a valid declaration from its producer. A
declaration names a loss the producer knows is there and can place.
`LossLedger::is_clean_except_declared()` is stricter: the ledger is declared,
and every declared incident counts exactly zero lost events. A valid
`StartupBoundary` counts zero, because the acquisition begins at the first
stamped event. `LossLedger::state()` names the four outcomes:

| `LedgerState` | `as_str()` | When |
|---|---|---|
| `Clean` | `clean` | No incident, and no anomaly other than `time_loops` |
| `CleanExceptDeclared` | `clean except declared` | Declared, and every loss counts zero events |
| `Unproven` | `unproven` | No evidence of loss: the only losses are a declared RAW or DAT end, declared zero-event losses, or a bounded partial last word |
| `LossyDeclared` | `lossy, declared` | Declared, but a declared loss may hold events, such as a programmed pixel mask |
| `Lossy` | `lossy` | An undeclared loss outside `Unproven`, or an anomaly other than `time_loops` |

These kinds cover file reads (`unievent_evidence::Declaration`):

| Declaration | The incident it covers | Who makes it |
|---|---|---|
| `StoppingBytes { max_bytes }` | `Capture / VerifiedEmptyTail`: withheld stopping-tail bytes proven to contain no events, bounded by `max_bytes` | `event-vision-sdk capture` and `bench --secs`, from the backend's frame accounting |
| `StartupBoundary` | `Capture / DeclaredStartupGap`: one boundary between the first frames, placed in an increasing host-time interval | The GenX320 capture accounting, when the first boundary is an ordinary step |
| `RawEof { payload_bytes }` | `Io / Unknown` at offset `payload_bytes`: the physical end of a RAW file read to its end | `RawReader`, after a full read. The DAT, AEDAT 4 and HDF5 readers declare nothing |
| `DroppedColumn { name, index, rows, bytes }` | `Decode / DroppedColumn`: one non-event column of a CSV or text file, with exactly `rows` rows, `bytes` value bytes and zero events | The CSV reader, for each column it reads past: every header column other than t, x, y and p when `drop_columns` is not given, or the columns it names |

The rules are strict. Each witness must count zero packets and zero words
and match the shape in the table. `StoppingBytes` requires an exact zero
event count. `StartupBoundary` and `RawEof` require an event count from 0
with no upper bound. `declare` refuses a declaration that does not fit. A
later change that breaks the fit removes it. A loss that only has the right
cause name, without the producer's declaration, still makes the ledger unclean.

A CSV read also ends with an `Io / Unknown` record for the end of the file,
which no declaration covers yet, so a CSV ledger is never clean except
declared, even when its only other incidents are dropped columns.

The label never claims the acquisition was complete. A RAW file read to its
last byte is unproven: its declared end may hide events, and nothing
in a RAW file proves the recording was not cut. An undeclared loss of any
size, such as events outside the sensor geometry, makes the ledger lossy.

Source: `docs/examples/src/completion_3.rs`. It reads a RAW file and prints
its notes, the three checks and the state.

```rust,ignore
{{#include ../../examples/src/completion_3.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin completion_3 -- <data-root>/data/hand_spinner.raw
cargo run --manifest-path docs/examples/Cargo.toml --release --bin completion_3 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

Output, for an OpenEB sample recording and then for the repository's GenX320
fixture:

```text
events read:             11965597
record:                  Io / Unknown, events Count { unit: Events, lo: 0, hi: None }, first_offset Some(49112384)
declarations:            [(source:1fbd07021fcf07f1/branch:0/incident:1, RawEof { payload_bytes: 49112384 })]
is_clean:                false
is_clean_except_declared: false
is_declared:             true
state:                   unproven
```

```text
events read:             11269
record:                  Io / Unknown, events Count { unit: Events, lo: 0, hi: None }, first_offset Some(98304)
note:                    BeforeFirstTimeBase { words: 5, events: Count { unit: Events, lo: 5, hi: Some(5) } }
declarations:            [(source:47c3abea765a662b/branch:0/incident:1, RawEof { payload_bytes: 98304 })]
is_clean:                false
is_clean_except_declared: false
is_declared:             true
state:                   unproven
```

Neither file lost an event the reader can see, and each end is declared, so
both are unproven: the end may hide events. The fixture's 5 events
before its first time word are a note with their exact count, not a loss.
The acquisition identity in `source:...` comes from the file's path and
metadata, never its content. Every read of the unchanged file at the same path
gives the same identity; yours differs from the one shown.

### In the CLI and in Python

`event-vision-sdk capture` and `event-vision-sdk bench --secs N` print `ledger_clean` and
`clean_except_declared` at the end of their report. The CLI's
`clean_except_declared` is stricter than the ledger predicate alone. It is
true only when, in addition:

- the source ended on its own or by a requested stop, and the lane received
  every data packet, with no loss, refusal, storage loss, byte gap, restart or
  stall;
- with host clearing on, announced withheld bytes equal the backend's
  measured stopping-suffix bound and `verified_empty_bytes`, and
  `unproven_withheld_bytes` is zero;
- the only startup loss is the one declared startup boundary;
- the backend's accounting shows no device error, short buffer, frame without
  a marker, sequence gap or reset;
- with `--archive`, the archive wrote every admitted packet and closed
  without an error.

Both commands exit with status 0 only when `clean_except_declared` is true and
no write failed. `ledger_clean` stays `false` for a GenX320 capture that
withheld stopping words, because its End is `Uncertain`. See the
[CLI reference](../reference/cli.md).

Python's `Ledger.clean_except_declared()` is the ledger predicate. See the
[Python API](../reference/python-api.md).

## Durable

"Durable" means two different things, and the SDK keeps them apart.

**While writing** (`unievent-record`), `Recorder::durability(ord)` gives the
state of record `ord`:

| `Durability` | Meaning |
|---|---|
| `Written` | In the open chunk, in process memory. A process crash loses it |
| `ChunkClosed` | Its chunk was handed to the operating system (`write` returned). A power cut can lose it |
| `Durable` | A `sync_data` issued after that write returned success |

It returns `None` for an ord not yet assigned and, after a failed write, for
any ord no successful sync covered. `Durable` means the operating system
reported the sync as done. The SDK cannot check that the storage device kept
its promise. When the recorder syncs is set by `Level`: at close only, at
most every interval, or after every chunk. Every level syncs at close.

**At close**, `CloseState` is `Done` or `DoneUnsynced(errno)`: the closing
records were written, but a sync failed with that error number, either the
one that acknowledges the records before close or the final one.
`Recorder::close_checked` returns that error itself.

**On recovery**, `Recovery::durability` is a `DurabilityLabel`. It compares
the sync acknowledgments with the records that survive. The recorder writes
an acknowledgment into the file after each successful sync, and the caller may
pass more (from health logs) to `recover`:

| `DurabilityLabel` | Meaning |
|---|---|
| `None` | No acknowledgment survives or was supplied. A closed file alone does not prove durability |
| `Covered` | Every record that an acknowledgment covers is present |
| `AcknowledgedMissing { first_absent, sync_index }` | Sync `sync_index` acknowledged a record that is missing, from `first_absent` on |

`Covered` speaks only about acknowledged records. Records written after the
last acknowledgment can be present in the file without any sync covering
them, and the label does not certify the final sync at close.

`Recovery::closed` says whether the closing record was found. Each boot gets
a `BootLabel` whose `uncertain` is `None` when the boot is complete, or a
`Cause` such as `EndUncertain`, `SourceDied`, `Cut` or `RecordsMissing`. A
recording made through a session keeps every loss its lane reports as an
explicit gap record, and recovery labels a boot with such a gap uncertain.
See [Recording a live session](../guides/record.md) and
[Archive and XDC1 format](../reference/formats/archive-xdc1.md).

## What to check, by goal

| You want to know | Check |
|---|---|
| The source stopped in order and nothing was lost before or after its End | `Health::tail` is `Complete` |
| Every admitted packet is in the session's storage | `Health::stored` is `Complete` |
| My consumer got everything | `LaneHealth::tail` is `Complete` |
| No event was lost or suspect anywhere the SDK can see | `LossLedger::is_clean()` on the capture ledger, plus the lane checks above |
| Every loss is a known, bounded boundary | `LossLedger::is_clean_except_declared()`; for a capture, the CLI's `clean_except_declared` |
| A record was synced while writing | `Recorder::durability(ord) == Some(Durability::Durable)` |
| Every acknowledged record survived in the file | `Recovery::durability == DurabilityLabel::Covered` |

See also [Live buffers](live-buffers.md) for why a lane misses packets, and
[Clocks and epochs](clocks-epochs.md) for what a sequence of sensor ticks can
and cannot prove.
