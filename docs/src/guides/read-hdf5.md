# Reading HDF5/ECF files

Prophesee HDF5 event files store events in a compressed dataset. ECF is the
event codec that compresses it. The SDK reads these files without depending on
`libhdf5`: it parses the HDF5 structure directly.

## File layout

- Standard HDF5 container.
- Event dataset at `/CD/events`: a chunked compound dataset with members
  `{x:u16, y:u16, p:i16, t:i64}`.
- Chunks compressed with the ECF filter (ID `0x8ECF`).
- Root attributes: `geometry` (`"WxH"` string), `generation`, `system_ID`.
- Trigger events at `/EXT_TRIGGER/events` are not decoded; the ledger counts them lost as
  `Decode / UnsupportedEventClass` (exact, or at least 0 when that dataset cannot be read).

The reader accepts only this event layout: exactly those four members,
little-endian, and the ECF filter alone. Any other layout returns
`H5Error::Unsupported`. A file without a `/CD/events` dataset returns
`H5Error::NotFound`, and a file that is not HDF5 returns `H5Error::NotHdf5`.

### Supported HDF5 layout

The reader parses the classic HDF5 layout that libhdf5 writes by default:

- superblock version 0 or 1, with 8-byte offsets and lengths;
- groups stored as a symbol table (a local heap plus a version-1 B-tree);
- version-1 object headers;
- chunked datasets (data layout version 3) indexed by a version-1 B-tree.

It refuses everything newer with `H5Error::Unsupported`: superblock version 2
or later, new-style groups, data layout version 4 and fractal heaps. It never
guesses at them.

## Open and read

```rust,ignore
use unievent_hdf5::Hdf5Reader;

let mut reader = Hdf5Reader::open("recording.hdf5")?;
let (batch, ledger) = reader.read_all()?;
println!("{} events", batch.len());
```

`reader.geometry()` returns the size from the root `geometry` attribute, or
32768 x 32768 when the file has none.

## ECF decoding

Each chunk is decoded on its own. A chunk starts with a 4-byte header that
holds the event count and two flags. The flags select how the coordinates and
polarity are stored. The rest of the chunk is a set of column streams:

1. **Timestamps.** A start time, then run-length coded steps. Each step holds a
   time increment and a repeat count (the number of events at that time). An
   escape sequence stores a large increment.
2. **Coordinates and polarity**, in one of three layouts chosen by the header:
   - y, x and polarity packed together, four events in 12 bytes;
   - y as run lengths, then x and polarity packed together, four events in
     6 bytes;
   - y as run lengths, x as masks (a base x plus a 5-bit mask for the next five
     columns) and polarity as run lengths.

The decoder is plain Rust with no compression-library dependency. It
bounds-checks every read. A chunk that fails to decode, or whose event count
is neither the count the dataset length implies nor the full chunk size, is
skipped and recorded in the ledger. An edge chunk that libhdf5 padded to the
full chunk size is read up to the dataset length. A chunk that HDF5 marks as
stored without the filter is read as raw 16-byte records.

## Hdf5Counters

The reader tracks:

- `chunks`: chunks indexed below the dataset extent; `events`: events
  delivered
- `bad_chunks`: chunks that failed decompression or validation, plus gaps
  and a missing tail in the chunk index
- `lost_events`: events lost from bad chunks
- `out_of_geometry`: coordinates beyond sensor dimensions (delivered)
- `polarity_not_binary`: polarity outside {0, 1}. For compressed (ECF)
  chunks, polarity is a single decoded bit. For raw (unfiltered) chunks, the
  stored signed 16-bit polarity is checked for anomaly counting, but only
  the low byte is delivered
- `cd_time_regressions` - strict decreases between consecutive emitted CD
  timestamps, including across chunks. Equal timestamps are valid
- `bad_chunk_refs`: chunk references that are off a chunk boundary,
  duplicated or overlapping; they are skipped
- `chunks_past_extent`: chunks indexed beyond the dataset extent, with
  `bytes_past_extent`, `events_past_extent` and `past_extent_unknown_count`

## Ledger entries

| Record | Source | Count |
|---|---|---|
| `Decode / CorruptPacket` | Chunks that failed to read or decode, that hold more events than the dataset length implies, or that are missing from the chunk index below the extent | Exact: the number of events the dataset length says those chunks held, while the file's bytes could hold that many. Otherwise from 0 up to what the bytes could hold |
| `Decode / Unknown` | ECF chunks that decode to fewer events than the dataset length implies. Every decoded event is delivered. A raw (filter-skipped) chunk with fewer bytes than its events need is a `CorruptPacket` | From 0 up to the declared events not stored (anomaly `declared_events_not_stored`): either the length overstates the file or events were lost |
| `Decode / TimestampRegression` | Consecutive emitted CD timestamps decrease, including across chunks | At least 0 with no upper bound, as for EVT3. Every event is delivered |
| `Io / Unknown` | Chunks indexed at or past the dataset extent (skipped) | From 0 up to the events stored in them, counted from the stored chunks. If any such chunk cannot be counted, at least 0 with no upper bound |

Out-of-geometry events and non-binary polarity are delivered and recorded as
anomalies. Skipped chunk references are recorded as an anomaly too.

An intact file has no loss records. The dataset declares its own length, so the
reader checks every chunk against it and has no end-of-file uncertainty to
record. `events_lost()` is then an exact zero (`lo: 0, hi: Some(0)`).

The reader opens one clock epoch (microsecond, `Opening::Start`).

## Parallel decoding

`read_all()` decodes chunks in parallel, on up to 4 threads (at most the
available CPU cores), when the file has at least 16 chunks and 65,536
events. The accounting and delivery follow the chunk order of the dataset
(sorted by logical start position, not physical byte order).

## Full example

Source: `docs/examples/src/read_hdf5.rs`

```rust,ignore
{{#include ../../examples/src/read_hdf5.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_hdf5 -- <recording.hdf5>
```

The output below comes from `hand_spinner.hdf5`, the HDF5 version of the
`hand_spinner` Prophesee sample that the SDK tests read (see `fixtures.toml`
in the repository root). For a file that is in the repository, use
`crates/unievent-hdf5/fixtures/tiny_1.hdf5`, a one-event synthetic file. Its
output is below the first one.

**Output** (`hand_spinner.hdf5`):

```text
geometry: 640x480
events:   11965597
lost:     Count { unit: Events, lo: 0, hi: Some(0) }
t range:  16 .. 4999999 us
```

**Output** (`tiny_1.hdf5`):

```text
geometry: 1280x720
events:   1
lost:     Count { unit: Events, lo: 0, hi: Some(0) }
t range:  1000 .. 1000 us
```

## Edge cases: refused layout, failed chunk

Source: `docs/examples/src/read_hdf5_2.rs`

```rust,ignore
{{#include ../../examples/src/read_hdf5_2.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_hdf5_2
```

The program builds synthetic HDF5 files in memory (the HDF5 structure is
written directly because the SDK's test builders are not public) and reads
each.

**Refused modern layout**: a file with superblock version 2. The reader
supports only versions 0 and 1 (the classic layout that libhdf5 writes by
default). Anything newer returns `H5Error::Unsupported`.

```text
=== Refused modern layout (superblock v2) ===
H5Error::Unsupported: superblock version 2 (only 0 and 1)
```

**Failed chunk with ledger accounting**: a file with two chunks of 4 events
each. The second chunk's data is corrupted and its filter mask is set to
"filter applied", so the reader attempts ECF decode and fails. It delivers the
4 events from the first chunk and records the 4 events of the second chunk as
`Decode / CorruptPacket` loss.

```text
=== Failed chunk with ledger ===
events:     4
lost:       Count { unit: Events, lo: 4, hi: Some(4) }
Hdf5Counters { chunks: 2, events: 4, bad_chunks: 1, lost_events: 4, out_of_geometry: 0, polarity_not_binary: 0, cd_time_regressions: 0, events_beyond_dataset_len: 0, bad_chunk_refs: 0, chunks_past_extent: 0, bytes_past_extent: 0, events_past_extent: 0, past_extent_unknown_count: 0, short_chunks: 0, short_events: 0 }
  Decode / CorruptPacket: Count { unit: Events, lo: 4, hi: Some(4) }
```

**Open errors**: a file whose root group names `XX` instead of `CD` is
refused with `NotFound`; a damaged group B-tree signature is refused with
`Corrupt`. The last line calls `ecf::decode_chunk` directly on 8 bytes of
`0xFF`: it returns `EcfError`, which `Hdf5Reader` never passes on (it
records a lost chunk instead, as above).

```text
=== Open errors ===
no /CD group:      NotFound("CD")
damaged B-tree:    Corrupt("group B-tree node signature or type")
ECF decode_chunk:  EcfError("too many events in chunk")
```
