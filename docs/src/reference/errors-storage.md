# Storage errors

Errors from the XDC1 codec and from the archive recorder and recovery code.

## XDC1 codec Error (unievent-codec)

The codec decodes XDC1 payloads inside archive records. Every variant except
`Budget` means the payload is not valid XDC1:

| Variant | When | Meaning |
|---|---|---|
| `Length` | The body is shorter than its header, or the stated lengths do not add up to it | Truncated or wrong-length payload |
| `Header` | A reserved byte is not zero, or the lead is above 7 or above the payload length | Invalid XDC1 header |
| `Column` | A column's zstd frame does not decode to its stated length, or a stored column's two lengths differ | Column data corrupted |
| `Tag` | A tag byte in the reserved range 0x81 to 0xFE | Malformed word stream |
| `ColumnUse` | A column is read past its end, or a column byte is left unused | Structural mismatch |
| `Range` | A decoded x or y above 0x7FF, or a TIME_HIGH change of 2^28 or more | Values exceed format limits |
| `Budget` | The payload is above the per-record limit, or a buffer or decoder did not fit in the workspace | Not a defect of the input. Adjust `DecodeBudget` |

## DecodeBudget

`DecodeBudget` limits what one archive read may allocate. It is defined in
`unievent-codec` and re-exported by `unievent-record`.

```rust,ignore
pub struct DecodeBudget {
    pub per_record: u64,
    pub workspace: u64,
    pub aggregate: u64,
}
```

| Preset | per_record | workspace | aggregate |
|---|---|---|---|
| `DEFAULT` | 64 MiB | 256 MiB | unlimited |
| `bounded(retained)` | 64 MiB | 256 MiB | `retained` |

- `per_record` is the most bytes one returned record may hold.
- `workspace` is the most temporary bytes held at once while one record or chunk
  decodes. It covers a chunk's records, XDC1 columns, scratch space for JSON
  records and the memory of zstd decoders.
- `aggregate` is the most bytes the whole read may retain.

Use `bounded()` for untrusted files. It caps the charged retained bytes: the
returned records with their bookkeeping, the channel table and, in `Strict`
mode, copies of the data section. It does not cap total memory. The byte string
you pass to `recover()` and the per-read state whose size follows the input
(the offsets the walk tracks, the lists of holes) are not charged.

```rust,ignore
let budget = DecodeBudget::bounded(512 * 1024 * 1024);
```

A `Budget` error means a record, a chunk or the total did not fit the budget
you passed. The file is not necessarily damaged.

## Archive errors

### OpenError

`Recorder::open(out, settings, probe, rid, realtime_ns, monotonic_ns)` returns
this error when it fails to start a recording.

| Variant | When |
|---|---|
| `Envelope { need, rate }` | The declared rates need more than 0.9 of the measured write rate of the storage (bytes per second) |
| `Io(io::Error)` | The storage probe failed, the opening writes (magic, header, session record) failed, or a temporary index file could not be created |

### RecordError

`Recorder::packet()` returns this error when it fails to write one admitted
packet.

| Variant | When |
|---|---|
| `Io(io::Error)` | The write failed or took longer than `sync_stall`, the compressor failed, or the recorder is already poisoned. A failed write poisons the recorder: it refuses every later record |
| `Unbound` | The packet's (stream, boot) has no `event_vision_sdk.source` record yet, or its declaration digest differs |
| `NotAPacket` | The bytes are not one wire v1 packet. Such a frame belongs on the refused lane (`Recorder::refused`) |

### ReadError

`recover()` and `recover_within()` return this error when recovery cannot
return a result:

| Variant | Modes | When |
|---|---|---|
| `Profile` | All | Not an MCAP file, or not profile `event-vision-sdk` v1. The reader never guesses |
| `Budget { offset, need }` | All | The record at `offset` needs `need` bytes, and they do not fit the caller's `DecodeBudget`. The file is not necessarily damaged |
| `Strict { offset, what }` | `Strict` | `Strict` found a defect at this byte offset. `what` is a short name for the defect |

`PointInTime` and `Salvage` do not return other damage as an error. They stop
at it (`PointInTime`) or step over it (`Salvage`), and report it in the
`Recovery` they return. `Profile` and `Budget` are the exceptions: they end
every mode. In `Salvage`, one case is not an error: a candidate found by the
forward scan that does not fit the budget is skipped and listed in
`over_budget`.

### Stop

`Recovery::stop` says where the recovery walk ended:

| Variant | Meaning |
|---|---|
| `End` | At the footer, the last record of a closed file |
| `Cut` | The bytes ran out before the footer, usually inside a record |
| `Invalid` | At a record that failed a check |

### Closing a recording

`Recorder::close(self, reason: CloseReason, now_ns: u64) -> io::Result<(S, CloseState)>`
consumes the recorder. On success it returns the storage you gave to `open`,
and the terminal state:

```rust,ignore
let (storage, state) = recorder.close(CloseReason::Stop, now_ns)?;
```

`close` first flushes and syncs the pre-close records (a **proof sync**), writes
a `durable_up_to` acknowledgment and the closing record, then writes the last
chunk, the end-of-data record, the summary and the footer, and performs a
second, **final sync**. It returns `Err` when an earlier failed write poisoned
the recorder, when a write fails, or when either sync takes longer than
`sync_stall` (error kind `TimedOut`). A sync that fails in any other way is not
an `Err`. It gives `CloseState::DoneUnsynced`.

`Recorder::close_checked(self, reason, now_ns) -> io::Result<S>` does the same
and returns the original sync error, with its `io::ErrorKind`, instead of
`DoneUnsynced`.

| `CloseReason` | Meaning |
|---|---|
| `Stop` | The caller stopped the recording |
| `Failed` | A source, session or recorder-lane failure ended the recording |
| `SourceEnd` | The source ended |
| `EvidenceOverflow` | The session ended the recording lane because more control and loss records were waiting than its bound allows |

| `CloseState` | Meaning |
|---|---|
| `Done` | Both the proof sync and the final sync succeeded |
| `DoneUnsynced(errno)` | The file is closed, but one of the two close-time syncs failed. `errno` is the OS error number, or -1 when the error has none. A pre-close sync failure followed by a successful final sync still produces `DoneUnsynced`; `close_checked` returns the original pre-close error |

### Recovery vs ReadError

`recover()` returns a `Recovery` struct that holds the records it
accepted, how far the log is gap-free (`k`), a label for each boot, the
`stop` position, the byte ranges `Salvage` skipped (`holes`) and the offsets of
candidates that did not fit the budget (`over_budget`). In `Salvage` mode,
damage does not stop recovery. The byte ranges the salvage walk skipped are
listed in `holes` beside the valid records. A record dropped during
cross-record checks can leave an ordinal gap without adding a byte range to
`holes`. A `Recovery` does not mean the file is whole. Read `stop`,
`boots`, `holes` and `over_budget` before you rely on `records`.

### Examples: budget exhaustion and unsynced close

Source: `docs/examples/src/errors_storage_1.rs`

1. **Codec budget exhaustion.** `unievent_codec::decode_within` with
   `payload_len=100` and `limit=0` returns `Error::Budget`.
2. **Unsynced close (pre-close sync fails).** A custom storage whose first
   `sync_data` returns an error produces `DoneUnsynced`. Recovery reports
   `durability: None` because the proof sync never wrote an acknowledgment.
3. **Unsynced close (final sync fails).** The second `sync_data` fails. Close
   still returns `DoneUnsynced`, but the proof sync succeeded, so recovery
   reports `durability: Covered`.

```text
1. codec budget exhaustion
  decode_within(payload_len=100, limit=0): Budget
2. unsynced close: pre-close sync fails
  close state: DoneUnsynced(28), syncs called: 2
  recovery: closed true, durability None
3. unsynced close: final sync fails
  close state: DoneUnsynced(28), syncs called: 2
  recovery: closed true, durability Covered
```
