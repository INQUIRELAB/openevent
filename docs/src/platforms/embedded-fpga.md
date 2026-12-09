# Embedded and FPGA targets

event-vision-sdk splits into two tiers:

- **T0, the portable tier.** Seven crates that build without the Rust standard
  library (`no_std`) and allocate nothing. They can run on a microcontroller, in
  an FPGA's soft core, or in WebAssembly.
- **T1, the host tier.** Everything else: file readers, the session, the
  archive, the CLI and Python. They need `std` and a heap.

The line between them is a byte format, the contract's wire format. A T0
producer writes packets into its own buffer. A T1 host decodes and admits them.
The two share nothing but bytes and one declaration.

What exists today, and what does not:

- The T0 crates exist and build for `thumbv7em-none-eabihf` (an Arm Cortex-M4F
  or M7 with a floating-point unit) and `wasm32-unknown-unknown`.
- The contract names microcontroller and FPGA sources (`Boundary::McuFiltered`,
  `Boundary::FpgaOutput`).
- The SDK ships **no** firmware, **no** FPGA design, **no** backend for such a
  device and **no** link transport (UART, SPI, USB). To use one, write a host
  backend that reads its packets, see [Writing a backend](../contributing/backend.md).

## The portable crates

| Crate | What it gives a device | Without allocation |
|---|---|---|
| `unievent-core` | `EventCD`, the `Sink` trait, sinks over caller buffers (`AosBatch::with_buffer`, `Each`, `CountSink`), counts with bounds, ids | everything |
| `unievent-clock` | Clock epochs and host-time mappings | everything |
| `unievent-evt` | The EVT 2.0, 2.1 and 3.0 push decoders | the decoders; the encoders need `alloc` |
| `unievent-filter-k` | Region of interest, pixel mask and background-activity filter over caller state | everything |
| `unievent-contract` | Packet records, the source declaration (`BackendContract`), wire encode and decode, admission | everything |
| `unievent-stream` | The borrowed `EventSlice` | the slice; the owned `EventBatch` needs `alloc` |
| `unievent-evidence` | The loss taxonomy and `DecodeCounters` | those; the `LossLedger` needs `alloc` |

`unievent-contract` and `unievent-filter-k` contain no `unsafe` code
(`forbid(unsafe_code)`). For each crate's features, see
[Feature flags and platform gates](../reference/features.md).

Build them as the acceptance gate does:

```bash
rustup target add thumbv7em-none-eabihf
cargo build --no-default-features --target thumbv7em-none-eabihf \
  -p unievent-clock -p unievent-core -p unievent-stream -p unievent-evidence \
  -p unievent-evt -p unievent-contract -p unievent-filter-k
```

This build is checked by `cargo xtask ci` on Linux x86-64 for this target and for
`wasm32-unknown-unknown`. `--no-default-features` matters: `unievent-evt`,
`unievent-stream` and `unievent-evidence` turn on `alloc` by default.

## What stays on the host

Some parts of the contract exist only on the host, because a single producer
cannot know them (`CONTRACT.md`, "Where each semantic lives"):

| Kept on the host | Why |
|---|---|
| Incidents in the loss ledger | An incident joins evidence across sources and stages that no one producer sees |
| Mapping sensor time to host time | It needs host arrival times; a producer has no host clock |
| Host arrival stamps | Only the host knows when a packet arrived |
| Publishing the declaration | The host backend publishes it once; the producer's copy is a `static` |

The producer sends the evidence these are built from: sequence numbers, counter
readings and its End record.

## Rules a producer follows

The full byte table is in [The contract wire format](../reference/formats/contract-wire.md).
The rules that shape a device design:

- **The declaration is a `static`.** Every field of `BackendContract` borrows,
  so it builds at compile time. Each packet carries the declaration's 64-bit
  digest. A host that links a different declaration refuses every packet.
- **Sequence numbers** count from 1 per stream and boot and never wrap. Only a
  bare heartbeat (no counter readings, no extensions) repeats the last number.
  So a lost packet always leaves a gap.
- **Counter readings are cumulative** since the boot. A lost packet loses no
  count.
- **The header comes first.** It states `payload_len`, so a producer that
  streams its payload holds up to one packet (`max_packet`) before it sends.
- **CRC.** Every packet ends with a CRC-32C. Wire minor version 1 requires
  `Coverage::Packet`: the CRC covers the entire packet, header and payload.
- **End** is written only by the producer, on an orderly stop. Its `tail` says
  whether anything after the last packet may be lost.
- **Little-endian** on the wire, whatever the device.

Wire format v1 is a draft: `CONTRACT.md` says it is not frozen until
cross-backend fixtures pass.

## Example: decode, filter and send without a host runtime

The device side of this program uses only T0 crates and caller buffers:

1. An `Evt21Decoder` decodes EVT 2.1 words from 4 KiB chunks, as a DMA ring
   would deliver them.
2. `AosBatch::with_buffer` collects the events into a 96-event array the
   caller owns, and hands over up to 95 at a time.
3. `Filter::run` runs a background-activity filter with 16-bit tick state the
   caller owns.
4. Each batch of kept events becomes a `Decoded` packet with one counter
   reading, the events the filter removed. `Packet::encode` writes it into a
   1,620-byte buffer the caller owns.

The host side decodes each packet as a view into the received bytes
(`Packet::decode`) and admits it in order (`Admission::admit`). Then the
program damages the link four ways.

The program itself runs on a host: it reads the input file with `std`, keeps
the link in a `Vec`, and sizes the filter state as a stack array.

Source: `docs/examples/src/embedded_fpga_1.rs`

```rust
{{#include ../../examples/src/embedded_fpga_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin embedded_fpga_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output** (Linux x86_64, 2026-10-21):

```text
memory the device side holds:
  decoder state         488 bytes (Evt21Decoder)
  filter state       220330 bytes (110165 x u16)
  event buffers        3056 bytes
  packet buffer        1620 bytes
  host admission         64 bytes (Admission)
declaration digest  0xf9aa5cf60b5ae709

device: 12288 words in, 11269 events decoded, 1626 kept, 9643 removed by the filter, 5 before the first TIME_HIGH
        filter: 3424 without support, 6219 without support but uncertain (their window reaches before the first event)
link:   190 packets, 45040 bytes
host:   1626 events admitted, filter reading Some(9643), kept + removed = 11269
        seq 190: End, tail Complete

damage on the link:
  packet 4 dropped:         seq 5: admitted, seqs 4..=4 lost before it
  one payload bit flipped:  decode refused: Crc { stored: 1559781977, computed: 3016231232 }
  one payload bit flipped:  seq 5: admitted, seqs 4..=4 lost before it
  packet 4 sent twice:      seq 4: refused, Behind
  host links another build: seq 1: refused, Contract
  host links another build: seq 2: refused, Contract
```

What the output shows:

- **Memory.** The sizes are on this x86_64 host; a 32-bit device can differ.
  The EVT 2.1 decoder holds 488 bytes of state, its loss counters
  (`DecodeCounters`) and its table of up to 4 sensor-time holes included. The filter state is the largest buffer: one 16-bit tick
  per pixel of the padded 320x320 array, plus validity bits. A smaller region
  of interest shrinks it. `Filter::state_len` gives the size for a region.
- **Accounting closes.** The host received 1,626 events and a reading of 9,643
  removed: 11,269 together, the number the device decoded. The 5 events before
  the first TIME_HIGH word were dropped by the decoder. The declaration names
  this in its blind spots, because this device sends no counter for it.
- **The filter's first window.** The input covers about 16 ms, and the filter
  window is 10 ms. Events whose window reaches back before the first event
  cannot be judged fairly, so the filter counts them apart (6,219 here).
- **A lost packet is a gap,** never an error: packet 5 is admitted and names
  seq 4 as lost.
- **A damaged packet is refused** by its CRC before admission sees it. The
  next packet then shows the gap.
- **A repeated packet is refused** as `Behind`, and the admission state does not
  change.
- **Another build is refused.** The second host links a declaration with a
  different `max_packet`, so its digest differs and every packet is refused as
  `Contract`.
