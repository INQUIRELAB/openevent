# Glossary


**acquisition**: one capture or recording with its own history. Its identity is
either durable (below 2^63) or minted (at or above 2^63, made in this process).
A file reader opened on a path takes a durable identity from the file's path
and metadata (`AcquisitionId::for_file`), printed as `source:<hex>`: every read
of the unchanged file at the same path gets the same one. A minted identity
prints as `process:<hex>`.

**admission**: the host's check of every packet against the source's
*declaration*: order of sequence numbers, clock epochs, counters and causes. A
refused packet is reported, never delivered. See
[Contract wire format](../reference/formats/contract-wire.md).

**BAF**: background activity filter. Keeps events with recent spatial neighbors,
rejecting noise.

**bare heartbeat**: a `Progress` heartbeat with no counter entries and no
extensions. It repeats the last seq instead of taking the next one, so losing it
opens no gap. It proves the source is alive. The session neither admits,
stores nor delivers it, and it counts in no admission counter.

**batch**: an `EventBatch`: owned SoA storage of events plus marks.

**boot**: one start of a source. A restart takes a new boot ID, so sequence
numbers of two boots never collide.

**branch**: one branch of processing within an acquisition, numbered by
`BranchId`. Branch 0 is the trunk: capture and decode.

**cause**: why events were lost. A variant of the `Cause` enum: `CorruptPacket`,
`OutOfGeometry`, `TruncatedStream`, `BeforeTimeBase`, etc.

**CD event**: contrast-detection event. The primary event type from an event
camera: `(x, y, polarity, timestamp)`.

**chunk** (archive): a group of records that the recorder writes together as one
MCAP chunk. By default a chunk holds up to about 4 MiB.

**chunk** (HDF5): one block of the `/CD/events` dataset, normally coded with ECF.

**clean**: `LossLedger::is_clean()`: a ledger with no incidents and no anomalies.
A ledger with no loss incidents is still unclean when it records an anomaly, such
as a timestamp that stepped backward. The ledger of a full RAW or DAT read is
never clean: it ends with the unknown-loss record described under *complete*.
A GenX320 capture of two frames or more is not clean either: it holds the
startup boundary. The CLI's `ledger_clean` and Python's `ledger_clean` are
`is_clean()` and a complete capture together. Python's `clean` (on `Camera` and
`replay`) is the complete capture alone: the source ended complete, the lane
missed nothing, no write failed and no event is known lost. See
[Completion](../concepts/completion.md#clean).

**clean except declared**: `LossLedger::is_clean_except_declared()`: no
anomaly, every incident carries a valid producer *declaration* (a stopping
word, the startup boundary, or the end of a RAW file read to its end), and
every declared loss counts exactly zero events. A RAW end that may hide events
is *declared* (`is_declared()`) but not clean except declared. It never claims the acquisition was complete. The CLI's
`clean_except_declared` report field also checks the session, the lane and the
accounting, and decides the exit status of `event-vision-sdk capture` and
`event-vision-sdk bench --secs`. Python's `Ledger.clean_except_declared()` is the
ledger predicate. See
[Completion](../concepts/completion.md#clean-except-declared).

**clearing** (host clearing): the V4L2 stream zeroes each capture buffer on the
CPU, up to its last non-zero byte, before it goes back to the driver. A shorter
frame then leaves zeros, never an earlier frame's words. On for every public
opener; the latency tool opts out. See
[Live buffers](../concepts/live-buffers.md).

**complete**: said of a source, a file or a recording, and it means four
different things:
*coverage completeness* (every record or sequence number is present),
*source-tail completeness* (the source delivered everything it will produce),
*file closure* (the recorder wrote its closing records) and *durability* (the
file holds what each sync acknowledged). A RAW or DAT file cannot show
source-tail completeness: a cut on a word or record boundary leaves no trace.
Once the whole file is read, the reader records its end as an `Io / Unknown`
loss with an unbounded count (lower bound 0). That record is an end-of-file
witness. It does not mean an I/O failure happened. The RAW reader also
declares it (`RawEof`), so a RAW read can be *clean except declared*. An archive boot is complete
only when admission replay passes and a matching End record is present. See
[Archive and XDC1 format](../reference/formats/archive-xdc1.md).
In a live session, *complete* is a verdict on packets and sequence numbers,
never on events: the End record's `StreamTail::Complete`, and the session's
source, stored and lane tails (`unievent_session::Tail::Complete`). The source
tail is `Complete` only when End says so and no seq, byte range or overlap was
lost anywhere in the stream. A GenX320 capture that withheld stopping words
ends `Uncertain`: see *withheld bytes*. See
[Completion](../concepts/completion.md#complete).

**count**: `Count`: an interval `[lo, hi]` with a unit, representing a known
or uncertain quantity. `[0, None]` means unknown, never zero.

**CRC**: cyclic redundancy check, a checksum. Every archive record carries one,
and a packet's wire trailer carries one.

**credit**: a lane's right to keep one slot referenced. A lane that runs out of
credits misses packets and is told which, as `Lost` or `Skipped` items. Capture
never waits for a lane. See [Live buffers](../concepts/live-buffers.md).

**declaration**: two meanings. (1) A source's `BackendContract`: what it
publishes (records, counters, cause codes, clock rules, resources). *Admission*
checks every packet against it. (2) In a loss ledger, a producer's
`Declaration` on one incident: `StoppingBytes`, `StartupBoundary` or `RawEof`.
`LossLedger::declare` checks that the incident fits it. See *clean except
declared*.

**durable**: three meanings. (1) An acquisition identity below 2^63, chosen by
the caller or taken from a file, as opposed to *minted*. (2) While a recording
is written, `Durability::Durable` from `Recorder::durability(ord)`: a
`sync_data` issued after that record's write returned success. The operating
system reported the sync; the SDK cannot check that the device kept it. (3)
After the fact, `Recovery::durability` is a different check: whether every
record that a surviving or supplied sync acknowledgment covers is in the file
(`DurabilityLabel::None`, `Covered` or `AcknowledgedMissing`). `Covered` does
not mean every recovered record was synced. See
[Completion](../concepts/completion.md#durable).

**ECF**: the event codec of Prophesee HDF5 files (HDF5 filter ID `0x8ECF`). A chunk
starts with a header that gives the event count and picks one of three layouts
for y, x and polarity. Timestamps are stored as run-length-coded steps, with an
escape for large steps.

**End record**: `Record::End { last_committed_seq, tail }`, the last packet of a
source's stream. Its `tail` is `StreamTail::Complete` or `Uncertain(count)`. A
source that dies writes none.

**epoch**: a stretch of sensor time with one tick unit and no discontinuity.
Identified by `ClockEpochId(u64)`.

**event**: one contrast-detection observation: (x, y, polarity, timestamp).

**frame** (EVT2.1 capture): one capture buffer of 64-bit words from a camera,
ended by an end-of-frame marker word. It is a capture transport. The EVT2.1
format itself is a plain stream of 64-bit words, with no header word or payload
framing. In live capture, a frame is one V4L2 capture buffer the receiver
filled; `FakeDevice` and `event_vision_sdk.live.replay` cut a recording into the same
kind of frames.

**geometry**: sensor pixel dimensions (width x height), as `Geometry`.
`Geometry::MAX_EVT` (2048 x 2048) is the EVT address space, the 11-bit x and y
fields of every EVT format. The RAW reader falls back to it when a file declares
no geometry. It is not a limit on every geometry the SDK holds: DAT files
address 14 bits (the DAT reader falls back to 16384 x 16384), and `Geometry`
itself holds `u16` sizes.

**incident**: one loss, or one deliberate exclusion such as a filter's, in a
ledger, with the witnesses that report it. An anomaly is kept apart from the
incidents: it loses nothing but makes time suspect.

**lane**: one consumer's view of a session (`Builder::subscribe`), with its own
policy (`Required`, `DropOldest`, `DropNewest`), credits and health.

**lease**: bytes a source lends until its next call, such as a V4L2 buffer or a
`Packet<'_>` from `Backend::poll`. Nothing is copied while it lasts.

**ledger**: `LossLedger`: the record of one branch of one acquisition. It holds
the incidents, each with a count of lost events as an interval, and the
anomalies.

**mark**: a non-CD entry in a batch: a trigger, others record, or epoch
boundary, stored at its position in the stream, between the CD rows it fell
among. A mark records how many CD rows came before it, not a timestamp slot.

**MCAP**: the container format used by the SDK's archive recording.

**minted**: an acquisition identity made in this process (at or above 2^63)
with `AcquisitionId::mint`, as opposed to a durable identity the caller chose.

**ordinal**: the number of an archive record, counted from 1 across all record
classes. A missing ordinal shows a lost record.

**packet** (AEDAT 4): one block of an AEDAT 4 file: a stream ID, a size and a
flatbuffer body, compressed as the file header says (or not at all).

**packet** (contract): one unit of a source's stream on the wire: a header,
one record (`RawPacket`, `Decoded`, `Trigger`, `Aux`, `Config`, `Clock`,
`Progress` or `End`), optional extensions and a CRC-32C trailer. Packets the
SDK writes (wire minor version 1) cover header and payload with that CRC. Each
carries a sequence number (seq). See
[Contract wire format](../reference/formats/contract-wire.md).

**packet** (archive): one admitted transport unit: its header bytes as they
arrived and its payload, which the recorder codes with XDC1 or zstd or stores as
it is. It carries an ordinal and a CRC.

**preservation**: how faithfully a format keeps the original data.
`EventExact`: event values round-trip. `ByteExact`: wire bytes round-trip.

**recovery**: reading an archive with `recover()`. The reader checks each
record it reads and returns the ones that pass, so it also reads cut or damaged
files. A mode sets what it does after the first defect.

**replay**: three different things. *Payload replay*
(`unievent_backend_replay::Replay`): a RAW file's words as a backend's packets.
*Simulated capture* (`FakeDevice`, `event_vision_sdk.live.replay`): a recording cut into
receiver frames and fed to the real GenX320 backend. *Recorded deliveries*
(`RecordedReplay`, `unievent_record::recover`): the packets an archive
recorded. See [Replaying recordings](../guides/replay.md).

**representation**: a dense or sparse tensor computed from events: event count,
time surface, or voxel grid.

**restart**: with `Builder::supervise`, the session starts its backend again
after a failure, a silence or an uncertain End. A source that ran out of input
on its own (`Backend::finished()` is true) is not restarted, even when its End
is uncertain. The new start is a new *boot*. See
[Unattended operation](../guides/unattended.md).

**ROI**: region of interest. A rectangular pixel area for filtering.

**seq**: a packet's sequence number within one stream. A missing seq is a
lost packet. Session seqs continue across restarts.

**skipped**: `Item::Skipped { first, last, lost }`: a lane passed over seqs
`first..=last`. Only `lost` of them carried information the lane missed; the
rest were progress records that a later record replaced. See
[Completion](../concepts/completion.md#what-a-lane-receives-at-the-end).

**sink**: the `Sink` trait: receives decoded events by word class (`cd_vector`,
`cd`, `trigger`, `others`, `clock_epoch`, `flush`).

**slice**: an `EventSlice`: borrowed view of batch columns.

**slot**: one unit of the session's owned storage. The session copies each
admitted packet once, into a slot, and every lane reads it from there.

**stage**: where in the pipeline a loss occurs. A variant of the `Stage` enum:
`Capture`, `Transport`, `Decode`, `Filter`, `Represent`, `Io`.

**tail**: the verdict on the end of a stream. The End record's
`unievent_contract::StreamTail` (also exported under its older name `Tail`) is
`Complete` or `Uncertain(count)`. The session's `unievent_session::Tail` is
`Running`, `Complete { last }` or `Uncertain { last_committed }`, read as the
source, stored and lane tails. See
[Completion](../concepts/completion.md#complete).

**wire encoding**: the byte-level event format used by a sensor or file:
EVT2 (4-byte words), EVT2.1 (8-byte words), EVT3 (2-byte words).

**withheld bytes**: bytes of a GenX320 frame buffer that may be the sensor's but
that the backend does not publish. With host clearing, for a frame with its
end-of-frame marker: from the word that stopped publication, that word
included, to the last non-zero byte of the buffer, rounded up to a whole
8-byte word. For a frame without a marker, or one dropped or flagged with an
error: every byte written. Counted under the `WITHHELD` cause as possibly
lost, so a capture that withheld bytes ends `Uncertain`. The CLI declares the
stopping words of a clean capture (see *clean except declared*).

**witness**: evidence for an incident in the loss ledger: a loss record (its
counts) plus the spans that place it, in sequence numbers, sensor ticks or poll
time.

**word**: one encoded unit in a wire format. Size depends on the encoding:
4 bytes (EVT2), 8 bytes (EVT2.1), 2 bytes (EVT3).

**XDC1**: the archive's lossless payload coding for raw packets from EVT 2.1
sources. It sorts each 64-bit word into event, TIME_HIGH or other, splits the
fields into byte columns (y and TIME_HIGH as changes from the previous value),
and compresses each column with zstd. The writer now uses XDC2, which also
codes the time field, x and y as changes; readers decode both.
