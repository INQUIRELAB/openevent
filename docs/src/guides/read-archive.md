# Recovering archives

The archive keeps event packets exactly as they arrived. It is an MCAP file
(a general file format for recorded messages) with the profile name
`event-vision-sdk`, version 1. [Archive and XDC1 format](../reference/formats/archive-xdc1.md)
has the byte layout.

Reading an archive is called **recovery**. The reader checks each record it
reads and returns the ones that pass. It also reads files that were cut short or
damaged. What it does after the first defect depends on the mode.

The recorder codes each packet's payload when that makes it smaller:

- A raw packet from an EVT 2.1 source uses XDC1, the SDK's coding for EVT 2.1
  words.
- Other raw packets, decoded packets and auxiliary packets use zstd.
- Trigger packets and control packets are stored as they are.
- A payload whose coded form is not smaller is stored as it is.

## Recovery modes

A **chunk** is a group of records that the recorder writes together. By default
a chunk holds up to about 4 MiB.

| Mode | Behavior |
|---|---|
| `Strict` | Returns the whole file, or an error at the first defect. |
| `PointInTime` | Reads records in order, a chunk at a time. Stops at the first record or chunk that is cut or fails a check. Returns what came before it. |
| `Salvage` | Does what `PointInTime` does. Then it keeps the readable records of the chunk it stopped in, scans forward for the next place where valid records start, and reads on from there. |

Choose `Strict` to verify a file you wrote. Choose `PointInTime` for a file that
may have been cut, for example by a power loss. Choose `Salvage` for a damaged
file when you also want the records that come after the damage.

A chunk that repeats an earlier chunk byte for byte does not stop `PointInTime`
or `Salvage`. The reader skips it, lists it in `Recovery::duplicates` (its
offset, the offset of the chunk it repeats, and its ordinals) and reads on.
From Python, the ledger declares each one as the anomaly
`duplicate_chunk_at_<offset>_events`, whose count is the events of the records
it repeats, and counts them in `duplicate_chunks_skipped`. A record whose
ordinal repeats one already kept with different bytes is handled as
before. `Strict` refuses both.

`Salvage` does not promise every record that might be valid on its own. It
skips:

- a record whose session or channel declaration was lost earlier in the file,
  because the reader cannot tell what the record is;
- a record whose ordinal repeats one it already kept, other than a whole
  chunk repeated byte for byte (above);
- a record that fails a check against the other records (below).

### Checks across records

After the walk, every mode checks the records against each other. For
example, a packet must follow an `event_vision_sdk.source` record whose declaration
matches the packet. The counts in the closing record must match what was read.
The `durable_up_to` records, which acknowledge syncs to disk, must form an
unbroken chain from the first sync.

In `PointInTime` and `Salvage`, a record that fails a check is dropped. In
`Strict`, it is an error. A record that depends on a missing earlier record
cannot be judged. The reader keeps it and sets its `unverified` flag. A
`clock_map` record whose clock epoch or samples the replay of the packets did
not confirm gets the same flag in every mode.

### Errors in every mode

- `ReadError::Profile`: the bytes are not an MCAP file, or are not profile
  `event-vision-sdk` version 1.
- `ReadError::Budget`: a record, a chunk or the total needs more than the
  [budget](#decodebudget) allows. The file is not necessarily damaged.

`Strict` adds `ReadError::Strict { offset, what }`.

## Recover

```rust,ignore
use unievent_record::{recover, Mode};

let bytes = std::fs::read("recording.mcap")?;
let recovery = recover(&bytes, Mode::PointInTime, &[], &[])?;
println!("{} records recovered", recovery.records.len());
```

The third argument is a slice of `BackendContract` declarations that the host
holds for its sources. Pass an empty slice when you have none. The reader uses
the declarations the file stores. A host declaration with the same stream and
boot as a source in the file, but another digest, makes that boot uncertain with
the cause `AdmissionFailed` (in `Strict`, it is an error). The fourth argument
is health acknowledgments, `(sync_index, ord_through)` pairs that health logged
outside the file (empty when none are available). `recover()` uses
`DecodeBudget::DEFAULT`. For another budget, use `recover_within()`.

`recover()` returns a `Recovery`. It has no field of collected errors. The mode
does not remove damage from the file, so read these fields to see what was
left out:

- `recording_id`: the 16-byte ID that the session record stores.
- `records`: the returned records, in `ord` order.
- `k`: every ordinal from 1 to `k` is returned. Records can follow a gap, so
  `records` may hold ordinals above `k`.
- `closed`: the recorder's closing record is present and its ordinal is `k`.
- `stop`: where the walk ended. `End` means it reached the footer, the last
  record of a closed file. `Cut` means the bytes ran out before the footer,
  usually inside a record. `Invalid` means a record failed a check. With
  `Salvage`, this is where the last walk ended.
- `end_offset`: the byte offset where the last walk stopped.
- `boots`: one label per **boot** of each stream. A boot is one start of a
  source. A restart of the source begins a new boot. `uncertain` is `None` only
  when the boot is complete. Otherwise it names a cause, such as `EndUncertain` or
  `RecordsMissing`. See [what "complete" means](../reference/formats/archive-xdc1.md#what-complete-means).
- `holes`: the byte ranges that `Salvage` skipped. A range starts where a walk
  stopped and ends where the scan found valid records again, or at the input
  length when no later valid region exists. Records kept from the chunk where
  the walk stopped can lie inside the range.
- `over_budget`: the offsets where `Salvage`'s scan found a candidate that did
  not fit the budget, with the bytes it needed. The scan skips such a candidate.
  It does not treat it as damage.
- `durability`: `None` (no sync was acknowledged), `Covered`, or
  `AcknowledgedMissing` (it names the first absent ordinal and the sync that
  acknowledged it).
- `retained`: the bytes charged to the budget's aggregate limit.

With `PointInTime` or `Salvage`, check `stop`, `boots`, `holes` and
`over_budget` before you treat the records as the whole recording.

## Record types

Each recovered record is a `Rec` struct with the fields `ord`, `arrival_ns`,
`topic`, `body` and `unverified`. `body` is a `Body` enum with four variants:

- `Packet { stream, boot, seq, kind, bytes }`: an event packet. `bytes` holds
  the packet's wire bytes. `Packet::decode` in `unievent-contract` reads them.
- `Refused { stream, code, frame }`: a frame that admission or the wire decoder
  refused, kept as the transport delivered it.
- `Json { t, value }`: an evidence, clock or recorder record.
- `Meta { name, map }`: a profile metadata record (`event_vision_sdk.session` or
  `event_vision_sdk.source`).

## DecodeBudget

A small compressed file can grow large when it is read. A `DecodeBudget`
limits what one read may allocate. It has three limits:

```rust,ignore
pub struct DecodeBudget {
    pub per_record: u64,    // most bytes one returned record may hold
    pub workspace: u64,     // most temporary bytes held at once while one record or chunk decodes
    pub aggregate: u64,     // most bytes the whole read may retain
}
```

`recover()` uses the default budget: 64 MiB per record, 256 MiB of workspace
and no aggregate limit. For a file you do not trust, call `recover_within()`
with `DecodeBudget::bounded(n)`. It keeps the default per-record and workspace
limits and caps the retained bytes at `n`.

```rust,ignore
use unievent_record::{recover_within, DecodeBudget, Mode};

let budget = DecodeBudget::bounded(512 * 1024 * 1024); // 512 MiB retained
let recovery = recover_within(&bytes, Mode::PointInTime, &[], &[], budget)?;
```

The bytes that count against `n` are the returned records with their
bookkeeping, the channel table and, in `Strict` mode, copies of the data
section. Two things do not count: the byte string you pass in (the result of
`std::fs::read` above) and per-read state whose size follows the input, such as
the offsets the walk tracks and the lists of holes. So `n` is not a cap on
process memory.

The workspace limit is separate. It covers temporary bytes: the records of a
chunk being decoded, XDC1 columns, scratch space for JSON records and the memory
of zstd decoders.

A read that needs more than a limit fails with `ReadError::Budget`. It does not
quietly cut the result short. The one exception is the forward scan of
`Salvage`: it skips a candidate that does not fit and lists its offset in
`over_budget`.

## Preservation

The archive stores packets with `ByteExact` preservation: the header bytes
and payload of each packet are stored exactly as they arrived. This is
stronger than `EventExact` (used by the RAW and DAT writers), which preserves
event values but not the original wire encoding.

## XDC1 payload coding

XDC1 applies to raw packets from EVT 2.1 sources. Other payloads use zstd or
are stored as they are, as listed at the top of this page.

XDC1 compresses EVT 2.1 words without loss. It sorts each 64-bit word into
one of three classes (event, TIME_HIGH or other), splits the fields into byte
columns, and compresses each column with zstd. An event's y is stored as the
change from the previous event's y, and TIME_HIGH as the change from the
previous TIME_HIGH. These running values start at zero in every packet, so no
state crosses packets.

## Integrity

Every archive record carries an ordinal, counted from 1 across all record
classes, and a CRC (a checksum) that also covers the recording ID. A cut, a
flipped byte or a block from another recording fails the check. For random
damage, a damaged record passes with a probability of at most 2^-32 for each
record position the reader tries. The figure assumes the damage is random. A
CRC does not protect against someone who edits the file on purpose.

## Full example: write an archive, then recover it

Source: `docs/examples/src/read_archive.rs`

The example writes an archive from a RAW recording, recovers it, and checks that
the packets hold the original bytes. It uses
`crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw`. That file is a
96 KiB slice of an EVT 2.1 recording from a GenX320 sensor, and the SDK's tests
use it.

```rust
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use unievent_contract::{
    Acquisition, BackendContract, Boundary, ClockContract, Coverage, Entries, Extension, Extensions, Identity,
    Integrity, Observation, Packet, Preservation, Record, Resources, Tail,
};
use unievent_core::count::{Count, Unit};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
use unievent_raw::RawHeader;
use unievent_record::{recover, Body, CloseReason, FileProbe, Mode, Recorder, Settings, StorageDecl};

/// Payload bytes in one archive packet. It is a multiple of every EVT word size (2, 4 and 8 bytes).
const PACKET_BYTES: usize = 65_536;

/// The bytes of one packet of `contract` as they travel on the wire.
fn wire(contract: &BackendContract, seq: u64, record: Record, extensions: &[Extension]) -> Result<Vec<u8>, String> {
    let packet = Packet {
        stream: contract.identity.stream,
        boot: contract.identity.boot,
        contract: contract.digest(),
        seq,
        clock_epoch: ClockEpochId(0),
        tick_hz: 0,
        ticks: None,
        config: ConfigRef::Transition(ConfigEpochId(0)),
        coverage: Coverage::Packet,
        evidence: Entries::from(&[][..]),
        extensions: Extensions::from(extensions),
        record,
    };
    let mut out = vec![0; packet.wire_len().map_err(|e| format!("packet: {e:?}"))?];
    let n = packet.encode(&mut out).map_err(|e| format!("packet: {e:?}"))?;
    out.truncate(n);
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(raw_path), Some(archive_path)) = (args.next(), args.next()) else {
        eprintln!("usage: read_archive <recording.raw> <archive.mcap>");
        std::process::exit(1);
    };

    // Read the RAW file: the text header first, then the event words.
    let mut input = BufReader::new(File::open(&raw_path)?);
    let header = RawHeader::read(&mut input)?;
    let spec = header.format_spec()?;
    let mut payload = Vec::new();
    input.read_to_end(&mut payload)?;
    println!("raw file:  {}, {} payload bytes", spec.format.header_name(), payload.len());

    // The declaration of the source. The archive stores it, and every packet carries its digest.
    let contract = BackendContract {
        identity: Identity {
            stream: StreamId(1),
            boot: BootId(1),
            sensor: header.get("sensor_name").unwrap_or("unknown"),
            serial: None,
            versions: &[],
        },
        acquisition: Acquisition {
            boundary: Boundary::SensorWords,
            format: spec.format.header_name(),
            preservation: Preservation::ByteExact,
            aux: &[],
        },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: None, scratch: &[], bus: "file", memory: "owned", max_packet: (PACKET_BYTES + 4096) as u32 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    };

    // Write the archive. The recorder first measures the write speed of the storage. The probe writes 4 MiB to an
    // anonymous temporary file beside the archive and deletes it when the probe is dropped.
    let wall_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
    let mut recording_id = [0u8; 16];
    recording_id[..8].copy_from_slice(&wall_ns.to_le_bytes());
    recording_id[8..].copy_from_slice(&u64::from(std::process::id()).to_le_bytes());
    let settings = Settings { storage: StorageDecl { probe_bytes: 4 << 20, frame_ceiling: 200, byte_ceiling: 10 * 1024 * 1024, ..StorageDecl::default() }, ..Settings::default() };
    let mut probe = FileProbe::beside(Path::new(&archive_path))?;
    let mut recorder = Recorder::open(File::create(&archive_path)?, settings, &mut probe, recording_id, wall_ns, 0)?;
    recorder.source(&contract, 0)?;

    // A file has no arrival times, so packet n is stamped n microseconds after the recorder opened.
    let mut now_ns = 0u64;
    let mut packets = 0u64;
    for (i, piece) in payload.chunks(PACKET_BYTES).enumerate() {
        let offset = ((i * PACKET_BYTES) as u64).to_le_bytes();
        let extensions = [Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &offset }];
        let bytes = wire(&contract, i as u64 + 1, Record::RawPacket(piece), &extensions)?;
        now_ns += 1_000;
        recorder.packet(&bytes, now_ns)?;
        packets += 1;
    }
    // A RAW file cannot show that the source stopped in order, so the end record leaves the tail uncertain.
    let tail = Tail::Uncertain(Count::at_least(Unit::Events, 0));
    let end = wire(&contract, packets + 1, Record::End { last_committed_seq: packets, tail }, &[])?;
    now_ns += 1_000;
    recorder.packet(&end, now_ns)?;
    let (_file, state) = recorder.close(CloseReason::SourceEnd, now_ns + 1_000)?;
    println!("written:   {packets} raw packets and an end record, close state {state:?}");

    // Read it back and join the payloads of the raw packets.
    let file = std::fs::read(&archive_path)?;
    let recovery = recover(&file, Mode::PointInTime, &[], &[])?;
    println!("records:   {}", recovery.records.len());
    let mut recovered = Vec::new();
    for rec in &recovery.records {
        let what = match &rec.body {
            Body::Packet { .. } => "packet",
            Body::Refused { .. } => "refused frame",
            Body::Json { t, .. } => t.as_str(),
            Body::Meta { name, .. } => name.as_str(),
        };
        println!("  {}. {}", rec.ord, what);
        if let Body::Packet { bytes, .. } = &rec.body {
            if let Ok(Packet { record: Record::RawPacket(words), .. }) = Packet::decode(bytes) {
                recovered.extend_from_slice(words);
            }
        }
    }
    println!("ordered:   through record {}, closed {}", recovery.k, recovery.closed);
    println!("stop:      {:?}", recovery.stop);
    for boot in &recovery.boots {
        println!("boot:      {}/{} source tail {:?}", boot.stream, boot.boot, boot.uncertain);
    }
    println!("holes:     {}, over budget: {}", recovery.holes.len(), recovery.over_budget.len());
    if recovered != payload {
        return Err("the recovered packets differ from the RAW payload".into());
    }
    println!("payload:   {} bytes recovered, identical to the RAW payload", recovered.len());
    Ok(())
}
```

Run it from the repository root. It writes the archive to the current
directory:

```sh
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_archive -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw hand_wave2_slice.mcap
```

**Output**

```text
raw file:  EVT21, 98304 payload bytes
written:   2 raw packets and an end record, close state Done
records:   7
  1. event_vision_sdk.session
  2. event_vision_sdk.source
  3. packet
  4. packet
  5. packet
  6. durable_up_to
  7. closed
ordered:   through record 7, closed true
stop:      End
boot:      1/1 source tail Some(EndUncertain)
holes:     0, over budget: 0
payload:   98304 bytes recovered, identical to the RAW payload
```

How to read the output:

- The 98,304 payload bytes become two raw packets (65,536 and 32,768 bytes).
  The recorder adds a session record, a source record, a `durable_up_to`
  acknowledgment and a closing record. The example adds an end record as a
  third packet. That makes seven records, numbered 1 to 7 without a gap.
- `stop: End` and `closed true` show that the file was closed cleanly.
- `source tail Some(EndUncertain)` is expected. A RAW file cannot show whether
  the camera stopped in order or the file was cut, so the end record marks the
  tail as uncertain, with an unbounded count of lost events. An archive written
  from a RAW file, by this example or by `event_vision_sdk.archive.write`, reads back
  this way.
- The last line is the `ByteExact` guarantee at work: the packets hold the
  RAW payload byte for byte.

### Strict failure, salvage holes and budget exhaustion

Source: `docs/examples/src/read_archive_2.rs`

The example writes a small archive, then reads it in three ways:

1. **Strict mode on a truncated archive.** Cutting the file at two thirds
   produces `ReadError::Strict { offset, what: "cut" }`. `PointInTime` on the
   same bytes returns the valid prefix.
2. **Salvage with a flipped byte.** Flipping one byte in the data area makes
   `Salvage` skip the damaged range and resume. `holes` lists the skipped byte
   range, and the boot's uncertainty changes to `RecordsMissing`.
3. **Budget exhaustion.** `recover_within` with `DecodeBudget::bounded(0)`
   fails immediately with `ReadError::Budget { offset, need }`.

The archive stores the disk rate its probe measured, so the byte counts and
offsets below can differ by a few bytes from run to run.

```text
archive: 10731 bytes, 25 records, close state Done

1. strict mode on a cut archive
  ReadError::Strict { offset: 6580, what: "cut" }
  PointInTime: 17 records, stop Cut

2. salvage mode with a flipped byte
  24 records, stop End
  ordered through 5, closed false
  holes: 1
    2352..2716
  boot 1/1: uncertain Some(RecordsMissing)

3. budget exhaustion
  ReadError::Budget { offset: 62, need: 10777 }
```

### From Python

`event_vision_sdk.archive.write` does the same job in Python, and
`event_vision_sdk.archive.inspect` reports on the result:

```python
import event_vision_sdk

event_vision_sdk.archive.write("hand_wave2_slice.mcap", "crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw")
print(event_vision_sdk.archive.inspect("hand_wave2_slice.mcap"))
```

On the same file it prints one dictionary. `recording_id` is different in
every run. `end_offset` and `file_bytes` can differ by a few bytes, because the
archive stores the disk rate its probe measured:

```text
{'recording_id': '6163c230c5abe0182ba9d3c684618a57', 'records': 7, 'ordered_through': 7, 'closed': True, 'stop': 'End', 'end_offset': 40484, 'file_bytes': 40492, 'durability': 'covered', 'holes': [], 'over_budget': [], 'boots': [{'stream': 1, 'boot': 1, 'uncertain': 'EndUncertain', 'last_ord': 5, 'last_seq': {'raw': 2}}], 'packets': 3, 'raw_payload_bytes': 98304, 'topics': {'': 2, '/event_vision_sdk/1/control': 1, '/event_vision_sdk/1/raw': 2, '/event_vision_sdk/recorder': 2}, 'source': (1, 1, 'GenX320', 'EVT21')}
```

It agrees with the Rust output: seven records, closed, no holes, 98,304 bytes of
RAW payload in two raw packets plus the end record, durability `covered`, and an
uncertain source tail (`EndUncertain`).

`write` returns a dict with `packets`, `payload_bytes`, `file_bytes` and
`ratio` (file bytes over payload bytes). Given an `Events` object or a
structured array instead of a path, it first encodes the events as EVT 2.1 and
archives those bytes with a complete source tail. `inspect` takes a `mode` argument
(`"strict"`, `"point_in_time"` or `"salvage"`) and returns a dict that
summarises the `Recovery`: `recording_id`, `records` (the number of records),
`ordered_through` (this is `k`), `closed`, `stop`, `end_offset`, `durability`,
`holes`, `over_budget`, `boots`, `packets`, `raw_payload_bytes`, `topics`,
`source` and `file_bytes`. It does not return the records themselves.

With `archive_mode="verify_streaming"`, a recording's `header` is the snapshot
taken when it opens: `records`, `closed` and `complete` read `"pending"` and
keep that value. The settled values are in the ledger of the exhausted stream
and in `inspect(path)`.

### An archive from the conformance suite

The conformance suite keeps a small archive at
`crates/unievent-conformance/fixtures/archive_v1.mcap` (13,407 bytes). The
test `today_i8_archive_packet_identity` writes an archive with `Recorder` from
three simulated sources and checks that its records match this file, after it
sets aside the storage speed and the checksum that depend on the run. The
simulated frames include refused ones: an unknown critical extension, a
repeated sequence number, bytes that are not a packet and a damaged CRC.

Reading this file with `recover` returns 35 records: 31 messages and 4 metadata
records (one session and three sources).
