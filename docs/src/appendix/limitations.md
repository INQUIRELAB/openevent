# Known limitations

This page collects what event-vision-sdk does not do, or does only in part, in one
place. Each row says what happens and what you can do about it. The guides
explain each one in context.

Every row was checked against this head's source. A row marked *(recorded)*
rests on a recorded run instead, named on the linked page.

## Platforms and builds

| Limitation | What happens | What to do |
|---|---|---|
| Live capture needs Linux | The V4L2 module is compiled only on Linux. Elsewhere the CLI's live commands return `live capture needs Linux (V4L2)` (`live latency needs Linux (V4L2)` for `event-vision-sdk latency`), and Python's hardware construction raises `NotImplementedError` | Capture on Linux. Elsewhere, test against the fake, synthetic or replay sources ([Platform support](../platforms/support.md#live-sources)) |
| Python's `Camera`, `replay` and `available` are registered on every platform | Registration is unconditional. `Camera` and hardware replay raise `NotImplementedError` off Linux. File replay remains available on other systems | Use `event_vision_sdk.live.replay` for file replay anywhere; use Rust for hardware capture on Linux |
| Live capture on 32-bit ARM remains unverified | V4L2 ABI structures and ioctl sizes use the target's C types | Check live capture on the target before relying on it ([Platform support](../platforms/support.md#live-sources)) |
| 32-bit x86 (i686) is refused | `unievent-core` stops the build: `EventCD` must have an alignment of 8, and i686 gives 4 *(recorded in an earlier test round)* | Build for a 64-bit target |
| Big-endian targets | The Python extension refuses to build. No other crate was built for one | Use a little-endian target |
| Some crates need a C compiler | `zstd` (in `unievent-aedat`, `unievent-codec`, `unievent-record` and everything above them) and LZ4 (`unievent-aedat`'s default `native-lz4`) are compiled from C. A cross build fails without a C compiler for the target | Install the target's C compiler, or use only the pure-Rust crates ([What each part needs](../platforms/support.md#what-each-part-needs)) |
| Certification contains its direct child | `certify_process` kills and reaps its worker before returning after a timeout; detached descendant processes are outside that boundary | Rebuild each job inside `certify_worker` and keep its work in that child ([Adding a backend](../contributing/backend.md#what-certification-checks)) |
| The acceptance gate runs on Linux only | Elsewhere `cargo xtask ci` fails its host-tests step with `acceptance needs Linux` | Run the gate on Linux; use `cargo test` elsewhere |
| Embedded targets get the portable crates only | Seven crates build `no_std`. The SDK ships no firmware, FPGA design, device backend or link transport | Write the producer and a host backend yourself ([Embedded and FPGA targets](../platforms/embedded-fpga.md)) |

## Live capture with the GenX320

| Limitation | What happens | What to do |
|---|---|---|
| Hardware sensors | Built-in hardware backends cover the GenX320 over V4L2 (`unievent-backend-genx320`) and the Prophesee IMX636 over USB3 (`unievent-backend-imx636`). On V4L2, checked openers inspect the media graph before accepting an identity token or I2C chip ID as fallback; contradictory graph evidence rejects the device; an explicit `IdentityPolicy::BringUpUnchecked` skips the check | Use a checked opener in production and pass the right `--dev` or device selector |
| The driver must be set up already | The SDK reads the current format and never sets one. Only single-planar capture buffers are supported | Configure the driver for the sensor before capturing |
| The defaults are the Raspberry Pi 5's | `/dev/i2c-10`, the heap `vidbuf_cached` and the rp1-cfe counters path | Pass `--dev`, `--i2c` and `--csi2-regs`, and set the heap in a profile ([Live capture on Linux](../platforms/linux-live.md#the-four-interfaces)) |
| Receiver counters exist only on rp1-cfe and may need root | Without them the ledger cannot rule out discards in the receiver. The CLI first tries to open the receiver-counter file directly. `--receiver-helper` permits the `sudo -n` helper fallback when direct access fails. If neither path succeeds, the report explains why counters are unavailable. Python does not read them | Use direct file access, permit the helper with `--receiver-helper`, or accept the unknown. In Rust, attach them with `Genx320::with_receiver_from` |
| `with_receiver` without an earlier reading | Discards before its first reading are not counted, and that boot's End is uncertain | Take a reading before streaming and use `with_receiver_from` |
| A clean stream may not end `Complete` | With host clearing, the word that stops each frame is counted as withheld, so End may be `Uncertain` within those bytes. Capture and live bench can succeed when all uncertainty is validated as declared stopping or startup boundaries and the independent health checks pass; `ledger_clean` and `clean_except_declared` are separate outputs | Read the ledger and the tail bound |
| Clearing costs time on the capture thread | About 0.85 to 0.90 ms per frame under cache pressure on the Pi *(recorded)* | Keep it on. `event-vision-sdk latency` turns it off for timing and says so |
| Only two settings can be applied live | The backend declares two configuration facilities, `sensor.stc` and `sensor.stc_ms`. A CLI profile that requests unsupported settings (including explicit sensor keys) is refused by name; only `transport.v4l2_heap` is accepted for application | Set other sensor registers outside the SDK, and record them yourself ([Configuration](../reference/configuration.md)) |
| A failed capture may leave a partial file | Device opening precedes recording creation. Recording uses a temporary file; unpublished files are removed on drop. A failed device open writes a failure sidecar rather than leaving a header-only destination | Check the ledger file before you trust a recording |
| Python's `Camera(i2c="auto")` propagates bus failures | If the bus does not open, the error names the bus (for example `i2c /dev/i2c-10: …`). Pass `None` to skip the bus entirely | Pass the bus path or `None` |
| Stuck control threads limit new backends | A dropped backend waits 1 s for its control thread, then leaves it. When the abandoned-worker count reaches the limit, a new backend is refused with `WouldBlock`. Existing backends can still increment the count on abandonment | Restart the process |
| Boot history is bounded | The backend keeps the ledgers of the latest 64 boots whole. Older boots are folded into totals, without their detail | Read `boot_accounts()` before 64 restarts pass |

## Files

| Limitation | What happens | What to do |
|---|---|---|
| A RAW file has no end marker | Every fully read RAW file ends with an `Io / Unknown` loss, at least 0 events with no upper bound | Treat the open upper bound as "a cut cannot be ruled out" ([Reading RAW files](../guides/read-raw.md#the-uncertain-end-of-file)) |
| DAT timestamps are 32-bit | They wrap after about 71 minutes. The reader does not unwrap them; it counts each step back as a `time_regressions` anomaly | Split long recordings, or use RAW ([Reading DAT files](../guides/read-dat.md)) |
| AEDAT 4: one event stream, events only | IMU, frame and other streams are not decoded. Trigger-stream events are counted lost (`UnsupportedEventClass`). A polarity other than 0 or 1 is delivered as 1 and counted as an anomaly | Select the stream by name ([Reading AEDAT 4 files](../guides/read-aedat4.md)) |
| HDF5: pure-Rust ECF vs dataset layouts | `unievent-hdf5` reads Prophesee HDF5/ECF directly without libhdf5 (triggers at `/EXT_TRIGGER/events` are counted as `Decode / UnsupportedEventClass`); dataset HDF5 layouts (Gen1 list, DSEC plain, MVSEC, M3ED) are read through `unievent-datasets` / `openevent.open` (with `hdf5plugin` when external filters are required) | Use `openevent.open` for automatic layout detection across all supported HDF5 variants ([Reading HDF5/ECF files](../guides/read-hdf5.md)) |
| The archive codes EVT 2.1 only with XDC1 | Raw packets from other sources are stored with zstd | Nothing to do; storage stays byte-exact ([Recovering archives](../guides/read-archive.md)) |
| CLI archive command | `event-vision-sdk convert` converts between any registered input and output format (RAW, DAT, AEDAT4, HDF5, NumPy, CSV, Arrow and plug-ins). CLI capture writes an exact session archive through `--archive` with required byte and frame ceilings, while general archive writing uses Rust or Python | Use `event-vision-sdk convert` for file formats, `--archive` on capture for session archives, and Rust or Python for custom archive writing ([Introduction](../index.md)) |

## Writing and processing

| Limitation | What happens | What to do |
|---|---|---|
| The EVT 3.0 encoder and late timestamps | The encoder steps TIME_HIGH up from 0, about 2 bytes per 8.4 s of time before the first event, so a decode with `TimeBase::Absolute` returns the input exactly. A time at or past 2^44 µs (about 203 days) is refused with `EncodeError::TimeOutOfRange` | Shift times to start near zero, or write EVT 2.0 or 2.1 |
| Encoders trust the slice's column lengths | They index every column by the length of `t`. An `EventSlice` built by hand with a shorter column panics | Call `EventSlice::validate` before encoding |
| A time surface allocates on every call | `represent_into` reuses the output tensor, but the time surface allocates its per-cell table each call | Expect one allocation per time surface ([Building representations](../guides/representations.md)) |
