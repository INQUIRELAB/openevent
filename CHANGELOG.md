# Changelog

## 1.1.3

Added hour-scale continuous driving verification (up to 85.4 minutes on Gen1 and 13.2 minutes on 1 Mpx), validation-tuned periodic reset sweeps, a real-time 30.5-minute 25 W Jetson outdoor drive receipt, per-table source-data CSVs (820 of 820 printed table numbers verified), and the closed-form memory-law verifier aligned with the final manuscript (*OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment*). The core Rust workspace and Python `event-vision-sdk` package remain at `1.0.0`.

- Added `paper_repro/verification/verify_memory_law.py` verifying the closed-form single-mode accumulation envelope, wall-clock uncertainty identity and frequency-dependent reset-penalty law of Supplementary Note 5.
- Added `paper_repro/figure_data/fig3b_gain_ratio_envelope.csv`, `figS4_chained_85min_values.csv`, `figS4d_tuned_resets_values.csv`, `chained_85min_and_tuned_resets_summary.json`, `jetson_30min_outdoor_summary.json`, and 16 per-table source-data CSVs under `paper_repro/figure_data/tables/`, plus relabelled `tables_primary_values.csv` and updated `assets/fig3_cause_default.png`.
- Expanded `paper_repro/check_sources.py` to 15 offline headline checks covering the 85.4-minute continuous chains, 3-way gap controls, Gen1 validation-tuned reset sweep, and 30.5-minute 25 W Jetson outdoor drive.

## 1.1.2

Aligned off-grid S5-ViT input coupling in the Python SDK with Supplementary Note 5, updated README figures with the final publication panels, and cleaned figure source-data panel labels (*OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment*). The core Rust workspace and Python `event-vision-sdk` package remain at `1.0.0`.

- Updated `openevent.models._radial_and_rolling._cap_stepped_s5_for_dt` and `tests/test_radial_and_rolling.py` so off-grid `allow_offgrid=True` steps recompute step-wise nominal bilinear Tustin input gains alongside the radial pole cap, matching `paper_repro/operators/discrete_radial_cap.py` and Supplementary Note 5.
- Updated `assets/fig1_overview.png` and `assets/fig3_cause_default.png` to the final publication figures (biological retina/neuron overview strip, straight radial pole projections, and updated Fig. 3 panels).
- Cleaned `paper_repro/figure_data/fig3a_mode_decay_rates.csv` (1,440 mode rows only, removing 104 legacy rows) and aligned panel letters in `fig3a_mode_decay_rates.csv`, `fig3_cause_default_values.csv`, and `fig4_generality_clocks_values.csv` with the final manuscript figures.

## 1.1.1

Synced final publication figures and source-data additions aligned with the revised manuscript (*OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment*). The core Rust workspace and Python `event-vision-sdk` package remain at `1.0.0`.

- Updated `assets/` with the redesigned Figs. 3 to 6 (720-mode decay landscape, chronological Mamba-2 street views, unified raw-byte and layout exactness summary, and live Jetson pipeline).
- Added `paper_repro/figure_data/fig3a_mode_decay_rates.csv`, `m2_frames.npz`, and portable JSON receipt `m2_late_recall_summary.json` (all 2,489 late Gen1 Mamba-2 views: 0.00% without cap vs 78.31% with the 0.5 s cap), expanding `paper_repro/check_sources.py` to 12 headline checks and 56 SHA-256 checksums.

## 1.1.0

Paper-reproduction and documentation release aligned with the final manuscript (*OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment*). The core Rust workspace and Python `event-vision-sdk` package remain at `1.0.0`.

### Paper reproduction, operators and verification

- `paper_repro/operators/`: standalone self-tested modules for the exact bilinear Tustin discrete radial decay cap (`discrete_radial_cap.py`), causal Mamba-2 selective decay cap (`mamba2_selective_cap.py`), and 60 s empty-window silence lifetime probe (`silence_lifetime_probe.py`).
- `paper_repro/upstream_s5vit/`: `git apply`-verified one-line carry patch (`diff_carry.patch`), four-layer carry self-test (`selftest_carry.py`), stream-time AP bin scorer (`score_bins.py`), and continuous weight-edit script (`cap_ckpt.py`) reproducing the silent state-carry bug in `uzh-rpg/ssms_event_cameras` at commit `7c871b55`.
- `paper_repro/verification/`: standalone offline preregistration verifier (`grade_preregistration.py`), causal completion-time Availability AP selector (`availability_scorer.py`), pooled COCO AP helper (`fastap.py`), SSLA-Det state-carry hook points patch (`ssla_carry.diff`), and Linux single-arm streaming decoder benchmark (`stream_decoder_benchmark.py`).
- `paper_repro/figure_data/` and `paper_repro/splits/`: 38 verified source-data files (36 files in `figure_data/` plus the two official Gen1 and 1 Mpx test split lists in `splits/`, covering the eight-checkpoint silent-lifetime audit, public sealed prediction, 302 shared-object 1 Mpx sensitivity receipt, 18,000-step carried-state retraining, SSLA-Det and EventSSM boundary audits, three-duration FP64 sweeps, and 25 W Jetson live/replay logs) verified offline by `paper_repro/check_sources.py`.
- Updated `assets/`, `README.md`, `CITATION.cff`, and Jetson platform documentation to match the final verified benchmark figures and hardware runs.

### Removed

- Removed the superseded `paper_repro/note7/` directory and five older `v1.0.0` figure CSV summaries replaced by the final manuscript's source-data suite (still preserved in tag `v1.0.0`).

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
