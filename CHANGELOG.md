# Changelog

## 1.0.0

First public release of OpenEvent, under the Apache License 2.0
([LICENSE](LICENSE)).

### Continuous-streaming memory, model zoo and paper reproduction

- `openevent.models.apply_discrete_radial_cap`, `cap_s5_radial_poles` and
  `fp16_pole_check`: the radial decay cap `|a| <= exp(-dt/tau)` on discrete S5
  poles, with the input coupling unchanged and a float16 unit-circle check.
- `openevent.models.RollingHorizonS5`: a rolling physical-time horizon with
  closed-form complex64 taps for held drives on any clock.
- `openevent.bench` is now a package; `openevent.bench.nonvision_stream`
  generates the deterministic synthetic multi-timescale regression streams.
- `event_vision_sdk.input.ContractMismatchError` (a `ValueError`) and
  `Input.require`: a mismatch between two input descriptions names the first
  differing key and both values.
- `paper_repro/`: figure source data for *OpenEvent: continuous-time
  event-camera vision from raw sensor bytes to real-time deployment* (Figs. 1–6
  and Supplementary Figs. S1–S3); `check_sources.py` verifies both SHA-256
  digests and headline values.
- `paper_repro/note7/`: the Supplementary Note 7 track-consistent
  reversal-witness search (`chord_manski.py`, `run_manski_exact.py`) with
  `--pred-dir`, `--data-root` and `--out` flags and a synthetic self-test.

### Readers, decoders and event storage

- Read RAW EVT2, EVT2.1 and EVT3, DAT, AEDAT4, HDF5 and MCAP archives;
  provide portable event records, batches and clock epochs.
- Write directly into caller-owned event and column buffers; decode RAW, DAT
  and AEDAT4 in parallel; use native LZ4 and Zstandard paths.
- Keep readable events across timestamp regressions and report those
  regressions in counters and loss ledgers.
- One runtime format registry for the opener, CLI, Studio and Python: readers
  and writers by name, magic and extension; plug-ins from Rust, Python
  (`register_format`) or a manifest on `EVENT_VISION_SDK_FORMAT_PATH`; CSV/text
  and Arrow IPC readers; AEDAT4, HDF5, NumPy, CSV and Arrow writers; a
  `convert` command from any format to any writer that keeps the input loss
  ledger.
- One source registry behind `openevent.open`, the CLI and Studio: a file,
  `camera:N`, `genx320:DEV`, `replay:FILE`, `synthetic:` and plug-in schemes
  from manifests on `EVENT_VISION_SDK_SOURCE_PATH`. `openevent.sources()`, the
  `sources` command, `capture --source`, Studio's `--source` option and its
  source menu list them, with the reason any of them cannot open.
- `openevent.show` and `openevent.to_frames` render the same polarity frames as
  Studio, byte for byte, in a notebook, a window, the terminal or PNG files.

### Evidence, capture and session runtime

- Scoped loss incidents, witnessed bounds, independent acquisition identities
  and explicit completion declarations.
- Bounded session lanes, terminal records, controlled shutdown, supervised
  restarts and loss accounting across source failures.
- The GenX320 V4L2/I2C backend, receiver counters, DMA synchronization, camera
  controls and connected-sensor admission.
- Portable filter kernels, profile resolution, backend contracts,
  synthetic and replay backends, and deadline-bound process certification.

### Recording and replay

- The MCAP recorder and XDC1 codec, bounded decode budgets, salvage, replay,
  durable sync acknowledgments and source-rate storage admission.
- Archive identities and packet-local sequence evidence kept across
  supervised recording boots.

### Python, CLI and Studio

- The abi3 Python package (`import openevent`) with file readers, live
  streams, arrays, filters, representations, archives and ledgers; its version
  comes from Cargo, and coalesced batches are opt-in.
- Live capture and latency commands, validated CLI arguments, complete reader
  ledgers, and converted outputs published only after a successful write.
- Studio's file and live viewer, with optional browser acceptance suites.

### Checks, documentation and release process

- The acceptance gate (`cargo xtask ci`), invariant obligations, mutation testing,
  installed-wheel checks and runnable book examples.
- A declared minimum supported Rust version for the locked dependency set and
  an audit of every package license.
- Third-party notices, and security reporting through GitHub private
  vulnerability reporting (`SECURITY.md`).

### Dataset conventions

- AEDAT2 DVS128 files read with the jAER and libcaer convention by default:
  `x = 127 - stored x` and `p = 1 - stored polarity bit`, with `y` as stored.
  Pass `convention="raw"` (CLI and Studio `--convention raw`) to read the stored
  bits directly; `openevent.datasets.read_options("reach")` sets this for the
  Reach dataset. `convention` is refused on DAVIS and non-AEDAT2 files. Receipts
  record the convention under `reader.convention`, and reproduced reads apply it
  automatically.
- Note that Tonic 1.7.0 `read_dvs_128` swaps the axes and keeps the stored
  polarity, whereas `openevent.compat.tonic` matches Tonic 1.7.0 transforms bit
  for bit across 128 of 128 parity tests.
