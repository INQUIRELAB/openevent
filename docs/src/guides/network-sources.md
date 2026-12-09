# Live sources over a network

A camera on another machine, a sender replaying a recording, AEStream, or a ROS 2 node publishing event arrays: each
is a live source, and each runs through the same session, loss ledger, recorder and Studio view as the GenX320.

## Sources

`event-vision-sdk sources`, `openevent.sources()` and Studio's source menu list all four schemes, available on Linux. `ros2-dvs:` is
not the reserved `ros2:` scheme, which names a ROS 2 node backend that is not part of this build.

| `--source` (CLI, Studio) / `--dev` (Studio) | Wire | Loss counted |
|---|---|---|
| `tcp://HOST:PORT` | our framing: EVT 2.1, EVT2 or EVT3 words in packets with a sequence number and an event offset | exact, in packets and events |
| `udp://HOST:PORT` | the same framing, one packet per datagram; up to 64 reordered datagrams are put back in order | exact, in packets and events |
| `aestream://HOST:PORT` | AEStream's UDP words (`aestream` v0.6.4, `src/cpp/output/dvs_to_udp.cpp`) | not visible: the wire has no sequence number |
| `ros2-dvs://HOST:PORT` | one ROS 2 `dvs_msgs/msg/EventArray` (CDR) per UDP datagram, decoded by the ROS bag readers' decoder | not visible: the message has no sequence number |

Our framing is a 40-byte little-endian header, then the words: `"UEVN" | version 2 | format (2, 21 or 3) | flags
(bit 0: end) | epoch u64 | seq u64 | first_event u64 | events u32 | len u32`. Each packet starts with the time state (and
for EVT3 the row and vector base) in force where it starts, so it decodes alone: a lost packet loses only its own events.
The end packet carries no words and no events (`len` and `events` are 0); one that carries either is refused as malformed.
`epoch` names one run of the sender, which picks a new one each time it starts.

Exact counting covers the events in numbered packets. Loss before the sender framed its events, and damage inside a
packet that arrived, are outside it. A header whose `first_event` steps back or disagrees with the packet before it is
counted as inconsistent: the ledger records a `CorruptPacket` witness, and the `SequenceGap` record becomes `at_least`
with no upper bound, because every later offset is measured from the contradicted one. A packet whose seq or event
offset leaves no successor below 2^64 ends the source with an error. A packet from a new epoch before the old epoch's
end packet means the sender restarted: the stream ends there with an uncertain tail, and the restart is counted. The sender's `dropped_events` and the receiver's gap events count the same unit:
the CD events of the dropped packets, as the header states them. Network loss on UDP adds gaps the sender did not drop.
On UDP, an end packet that overtakes earlier packets waits up to 500 ms for them; those still missing are gaps.

## Capture and send

```text
event-vision-sdk capture --source tcp://0.0.0.0:7000 --out run.raw --report run.json
event-vision-sdk send --to tcp://127.0.0.1:7000 --file recording.raw --rate 20000000 --loop --secs 600
event-vision-sdk send --to udp://127.0.0.1:7000 --synthetic 3276800 --rate 50000000 --secs 60 --loop
```

- `capture` ends when the sender's end packet arrives, or after `--secs`. Its ledger records every missing packet as an
  exact `SequenceGap` (packets and events). The report's `completion` is one of:
  - `clean`: the session, the lane, the decoder and the recording lost nothing, and the end packet arrived.
  - `declared_gaps`: as `clean`, except for exact sequence gaps.
  - `stopped`: `--secs` ended the capture before the end packet; everything received up to the stop was recorded.
  - `uncertain`: something else happened, named in `uncertain_because` and recorded in the ledger: decoder losses,
    session loss, refusals or stalls, a session that did not finish within 5 s (`SourceError`), inconsistent headers,
    a sender restart, sequence exhaustion, malformed frames, a recording error, or a stream that closed without its end
    packet (`TruncatedStream`). `capture` then exits non-zero.

  Every report names its `witness` (the sender's packet numbering) and lists what it cannot see (`not_observed`); the
  ledger keeps that blind spot as a `Capture / Unknown` record with no upper bound, so `clean` means nothing was lost
  after the sender numbered its packets. That record is declared (`sender_scope`), so a complete capture, every
  numbered packet and the end packet received, stays `ledger_clean_except_declared`; the events the sender never
  framed are outside its scope, not counted as lost. A TIME_HIGH step past its 64 us unit is not read as loss: an encoder writes
  TIME_HIGH only when event time changes, so sparse data steps past its unit with nothing lost.
  `clean` and `declared_gaps` exit 0, and so does `stopped`, whose unproven tail is still recorded as a
  `TruncatedStream` witness with no upper bound.
- On AEStream and ROS 2 sources (`loss_observable: false`), the ledger always holds an `Unknown` witness with no upper
  bound, and `clean_except_declared_gaps` is false: network loss on these wires cannot be counted.
- The receiver queue, the reorder hold, the session buffers and the recording spool share one buffer-capacity budget,
  `--memory-mb` (default 300). The spool receives what the other three leave; the report lists each part. The budget
  counts buffer capacity, not process memory: allocator metadata, thread stacks and code come on top (the 2 h proof
  peaked at 73 MB of resident memory on the default budget).
- A recording writer that makes no progress for 60 s while the spool is full, or at shutdown, fails the recording:
  the capture ends `uncertain` with a `WriteError` record and counts the bytes left unwritten.
- `--out -` keeps the recording spool and discards the bytes. `--rss-log FILE` samples memory every 10 s.
- The sender's receipt names what it did not send: `unsent_tail_bytes` (a partial word at the end of the file),
  `pass_events` (the events in one pass) and `stopped_mid_pass` (`--secs` or a closed connection ended a pass early).
  The receiver cannot see either: its stream ends cleanly at the last numbered packet.
- A sender cannot make a live source wait. When its queue (`--queue`, packets) is full it drops whole packets and still
  numbers them, so the receiver counts them. `--loop` shifts each pass's time so the stream's time keeps rising.
- The format of a file comes from its RAW header; `capture --format` must name the same one (default `evt21`).

## Studio

`event-vision-sdk-studio --dev tcp://0.0.0.0:7000` (or `--source tcp://0.0.0.0:7000`) streams a network source in place of the camera; `/readyz` reports
`source_kind: "network"`, `camera_events` (events the picture decoded) and `source_events` (events the capture
thread acquired, counted before any lane). Studio's ledger records the source's sequence gaps as exact `SequenceGap` records. Its accounting state for AEStream
and ROS 2 sources is `declared_uncertain` when nothing else was lost. A stream that ends with its end packet shows the state
`ended`; Studio then opens the source again. Studio decodes EVT 2.1, so
its network sources take our framing in EVT 2.1, AEStream or ROS 2 event arrays.

## Limits

- The ROS 2 source reads CDR messages from a UDP socket. It has not been run against a DDS transport.
- `event_camera_msgs/EventPacket` is not decoded: the ROS readers decode `dvs_msgs/EventArray` only.
- ROS 2 times are nanoseconds. A live source keeps microseconds; events with a sub-microsecond part are counted in a
  counter and published at the microsecond below.
