<div align="center">

<h1>OpenEvent</h1>

<p><b>Continuous-time event-camera vision from raw sensor bytes to real-time deployment.</b></p>

<p>
<img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white">
<img alt="Rust 1.91+ and CUDA" src="https://img.shields.io/badge/Rust%201.91%2B-CUDA-B7410E?logo=rust&logoColor=white">
<img alt="18 format variants" src="https://img.shields.io/badge/formats-18%2F18-2E7D32">
<img alt="Zero-copy DLPack" src="https://img.shields.io/badge/DLPack-zero--copy-6A1B9A">
<img alt="25 W Jetson and ROS 2" src="https://img.shields.io/badge/25%20W%20Jetson-ROS%202-76B900?logo=nvidia&logoColor=white">
<img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
<img alt="INQUIRE Lab, University of Oklahoma" src="https://img.shields.io/badge/INQUIRE%20Lab-OU-841617">
</p>

<p>
<a href="#why-openevent">Why OpenEvent</a> ·
<a href="#install">Install</a> ·
<a href="#60-second-quickstart">60-Second Quickstart</a> ·
<a href="#key-benchmarks">Key Benchmarks</a> ·
<a href="#18-format-matrix-and-raw-byte-conformance">18-Format Matrix</a> ·
<a href="#reproduce-the-paper">Reproduce the Paper</a> ·
<a href="#citation">Citation</a>
</p>

<img src="assets/fig1_overview.png" width="100%" alt="OpenEvent overview: raw sensor streams, continuous-time memory, object detection and real-time 25 W edge serving on one physical clock"/>

</div>

OpenEvent unites raw event-camera decoding, continuous-time memory, object detection and 25 W edge execution on one physical clock. It opens 18 event-camera format and layout variants through one call, hands events to PyTorch, NumPy or JAX without a copy, runs a pinned model zoo through a single causal `step()` call, and serves models on files, live sensors and ROS 2 topics against physical-time deadlines. A native Rust core performs decoding; the Python package is `openevent`.

## Why OpenEvent

**Unbroken streams expose two opposite memory failures.** In the released S5-ViT repository (`uzh-rpg/ssms_event_cameras` at commit `7c871b55`), one line in `RVT/models/layers/s5/s5_model.py` silently discards carried state at every chunk boundary, in training and scoring alike. Fixing that single line collapses released S5-ViT-S from **46.6 to 14.7 AP** on the official Gen1 test split (470 recordings) as slow modes overfill past anything seen in short training clips. Gated ConvLSTM detectors fail in the opposite direction, losing up to **7.1 AP** when periodic resets are imposed.

**A training-free decay cap repairs state-space memory.** Capping each discrete per-step multiplier to fade at least as fast as a chosen time constant,

<p align="center"><b>|a<sub>k</sub>| &le; exp(&minus;&Delta;t / &tau;)</b>, &nbsp; with default &nbsp; <b>&tau; = T / 2</b> &nbsp; (half the training-sequence duration <i>T</i>)</p>

restores released S5-ViT-S to **47.2 AP** with zero retraining (**48.8 AP** on a matched 50 ms fine-tune), beats an 18,000-step half-streaming retraining by **5.8 AP**, generalizes to S4D, input-selective Mamba-2, 1 Mpx, roadside eTraM streams and irregular schedules, and lifts SSLA-Det (predicted not to collapse) by **2.3 AP** over resets. On a 25 W Jetson Orin Nano Super, the capped detector holds flat memory magnitude across a 65 s live Sony IMX636 stream (6.53 ms median latency, 8.12 W mean power) and reaches **47.80 AP** against 46.87 AP with periodic resets on 20 held-out Gen1 captures.

**Exact input contracts from raw bytes to inference.** Reading every OFF event as ON leaves tensor shapes intact and silently costs RVT Base **22.2 AP** on 1 Mpx. OpenEvent stores and checks each detector's input convention before inference, reproducing published accuracy within 0.5 AP for **25 of 25** released checkpoints (25 of 26 configurations across seven detector families) and matching reference event streams across all **495** audited files (493 bit-exact, 2 after DSEC's stored time offset).

<table>
<tr>
<td width="50%"><img src="assets/fig2_reset_audit.png" width="100%" alt="Unbroken streams collapse slow state-space models and favor gated detectors; silent memory lifetime ranks reset cost"/></td>
<td width="50%"><img src="assets/fig3_cause_default.png" width="100%" alt="Strict-stability controls isolate forward context (95.7 percent share) and validate the half-sequence decay cap"/></td>
</tr>
<tr>
<td align="center"><sub>Unbroken streams expose state-space overfill and gated reset loss; silent lifetime ranks reset cost across eight bounded checkpoints.</sub></td>
<td align="center"><sub>Short forward context drives overfill under strict stability; capping decay near half the training duration repairs frozen weights.</sub></td>
</tr>
</table>

## Install

| | Tested and supported |
| --- | --- |
| Operating systems | Linux x86_64/aarch64, Jetson Orin, macOS and Windows (source builds via `maturin`; tagged releases on GitHub) |
| Python | CPython 3.9 or newer (one abi3 wheel covers all versions) |
| Required | NumPy 1.23 or newer |
| Rust (source builds) | 1.91.0 or newer, plus a C compiler |
| Optional | CUDA GPU, PyTorch 2.4.1 or newer, TensorRT (edge serving), ROS 2 with `rclpy` (live topics only; bags need no ROS install) |

**From source (recommended).**

```sh
git clone https://github.com/INQUIRELAB/openevent.git
cd openevent/crates/unievent-py
pip install "maturin>=1.9,<2"
maturin develop --release
```

The release profile uses fat LTO, so the first build takes several minutes. The [x86 Linux guide](docs/src/getting-started/install-x86.md) and [Jetson guide](docs/src/getting-started/install-jetson.md) list native prerequisites. Tagged source and reproduction releases live on the [Releases page](https://github.com/INQUIRELAB/openevent/releases). The Python distribution is named `event-vision-sdk`; you import `openevent`.

**Extras.** Quote the name so the shell does not interpret brackets, for example `pip install -e ".[zoo]"` from `crates/unievent-py`:

| Extra | Adds |
| --- | --- |
| `[torch]` | PyTorch tensors through DLPack |
| `[zoo]` | model zoo dependencies (PyTorch, torchvision, hydra-core, einops, SciPy, pycocotools, h5py) |
| `[datasets]` | dataset readers (h5py, hdf5plugin, py7zr, Pillow) |
| `[train]` | detector training and COCO scoring |
| `[tonic]` | Tonic itself, for side-by-side checks against `openevent.compat.tonic` |
| `[polars]`, `[pyarrow]`, `[duckdb]` | table exports |

## 60-Second Quickstart

Every snippet below runs on the recording bundled inside the wheel.

### 1. Open any format and hand events to PyTorch, NumPy or JAX without a copy

```python
import numpy as np
import openevent as oe

rec = oe.open(oe.sample_evt3_path())          # format detected from the bytes
ev = rec.read()
print(len(ev), int(ev["t"][-1]))              # 28300 499888

vox = np.from_dlpack(oe.represent(ev, "voxel_grid", bins=5, output="dlpack"))
print(vox.shape, vox.dtype)                   # (5, 240, 304) float32

x = np.from_dlpack(oe.to_dlpack(ev, "x"))     # read-only view of decoder memory
print(x.dtype, x.flags.writeable)             # uint16 False
```

`torch.from_dlpack(...)` and `jax.dlpack.from_dlpack(...)` consume the same objects directly.

### 2. Keep your Tonic pipeline without per-event Python loops

```python
import openevent as oe
import openevent.compat.tonic as tonic

events = tonic.from_events(oe.open(oe.sample_evt3_path()).read())
transform = tonic.transforms.Compose([
    tonic.transforms.Denoise(filter_time=10_000),
    tonic.transforms.ToFrame(sensor_size=(304, 240, 2), n_time_bins=4),
])
print(transform(events).shape)                # (4, 2, 240, 304)
```

`openevent.compat.tonic` follows the Tonic 1.7 API and matches Tonic 1.7.0 bit for bit on 128 of 128 test cases. See the [Tonic migration guide](docs/src/migration/tonic.md).

### 3. Model zoo and saved input contracts

```python
import openevent as oe

print(len(oe.models.list()))                  # 25 model cards
card = oe.models.info("openevent-anytime-rvt-s-gen1")
print(card.sensor_wh, card.classes)           # (304, 240) ('car', 'pedestrian')
print(oe.datasets.list())                     # ['1mpx', 'dsec', 'dsec-det', 'dvsclean', 'fred', 'gen1', 'm3ed']
```

Cards cover RVT (T, S, B), S5-ViT (S, B), LEOD, SAST, EvRT-DETR, ReYOLOv8, SATE and the OpenEvent Anytime detectors across Gen1, 1 Mpx, PEDRo and eTraM. Twenty-two cards pin a checkpoint SHA-256 and load directly from `~/.cache/openevent/bundles` (or `$OPENEVENT_BUNDLES`). Three EvRT-DETR cards carry no pinned digest and are listed for completeness, and ReYOLOv8 cards cover PEDRo; the remaining six rows of Supplementary Table S16 were scored with upstream released weights.

```python
model = oe.models.load("openevent-anytime-rvt-s-gen1", device="cuda")
for w in oe.stream("drive.raw", window_ms=50):
    detections = model.step(w, w.t_end_us - w.t_start_us, t_end_us=w.t_end_us)
```

Fixed-clock S5-ViT cards validate their 50 ms schedule by default and keep their published chunk-reset cadence under `streaming="published"`. Calling `oe.models.cap_s5_radial_poles(model, tau_s=0.5, allow_offgrid=True)` caps every discrete pole at `|a| <= exp(-dt/tau)` in place, disables resets and enables arbitrary positive step intervals (`10 ms`, `150 ms`, sparse overload) with step-wise nominal Tustin input gains. `RollingHorizonS5` keeps only the last `T` of elapsed physical time with closed-form taps, and `openevent.bench.nonvision_stream` generates the deterministic multi-timescale synthetic regression streams.

### 4. Live streams and CLI

```python
import openevent as oe

for w in oe.stream(oe.sample_evt3_path(), window_ms=50, max_windows=2):
    print(w)
```

`oe.stream` reads files, shared-memory rings from a live sensor (`shm://<port>`), recorded ROS 2 bags (`.mcap`, `.db3`) and live ROS 2 topics (`ros2://...`).

```sh
openevent info "$(python -c 'import openevent; print(openevent.sample_evt3_path())')"
openevent formats
openevent bench --help
```

More examples live in [`examples/python/`](examples/python/), [`examples/ten_lines/`](examples/ten_lines/) and [`examples/recipes/`](examples/recipes/).

## Key Benchmarks

COCO AP on official test splits (and clean validation splits where marked). Detection, memory-lifetime, format-audit and hardware numbers below trace directly to [`paper_repro/figure_data/`](paper_repro/figure_data/); offline GPU event-grid parity (289.2 billion values) and Tonic parity (128 of 128 tests) are documented in Supplementary Note 4 and the [Tonic migration guide](docs/src/migration/tonic.md).

### Continuous-streaming memory across architectures and domains

| Model and benchmark | Periodic resets | Reset-free | OpenEvent decay cap |
| --- | :---: | :---: | :---: |
| Gen1 S5-ViT-S released (`n=470`, 50 ms) | 46.55 | 14.65 | **47.19** (0.5 s cap, unchanged weights) |
| Gen1 S5-ViT-S fine-tuned (`n=470`, 50 ms) | 48.13 | 15.54 | **48.77** (0.5 s cap, unchanged weights) |
| Gen1 S5-ViT-B released (`n=470`, 50 ms) | 47.72 | 21.91 | **48.34** (0.5 s cap, unchanged weights) |
| Gen1 S4D (`n=470`, stable by design, 50 ms) | 47.01 | 19.98 | **47.68** (0.5 s cap) |
| Gen1 Mamba-2 SSD (`n=470`, input-selective, 50 ms) | 41.84 | 2.67 | **43.34** (0.5 s selective cap) |
| Gen1 val SSLA-Det (`n=143`, 0/360 slow modes) | 34.44 | 30.55 | **36.70** (50 ms cap, +2.26 AP over resets) |
| 1 Mpx S5-ViT-S / S5-ViT-B (`n=120`, 50 ms) | 46.6 / 47.8 | 1.5 / 2.1 | **46.8 / 48.1** (0.25 s cap) · **48.0 / 48.8** (500 ms rolling horizon) |
| eTraM roadside S5-ViT-S `L=10` / `L=21` (`n=30`, up to 181 s) | 25.20 / 23.92 | 0.48 / 0.62 | **25.73 / 24.75** (`T/2` cap) |
| Gen1 gated ConvLSTM controls: RVT-S / SMamba (`n=470`) | 43.23 / 48.07 | **46.50 / 51.58** | No cap needed (resets hurt by 3.27 / 3.51 AP) |
| 25 W Jetson Orin Nano Super, S5-ViT-S, 20 Gen1 captures (1x / 4x / 12x) | 46.87 / 46.47 / 37.89 | 17.13 / 7.10 / 19.79 | **47.80 / 47.99 / 38.55** (compiled 0.5 s cap, 100% on time at 1x) |
| Gen1 85.4-min continuous chains (`n=465` cuts): S5-S / S5-B / Mamba-2 | 46.64 / 48.05 / 43.23 | 0.59 / 1.78 / 0.83 | **47.32 / 48.60 / 44.81** (beats val-tuned `K*=42` by +0.44 AP) |
| 25 W Jetson Orin Nano Super, 30.5-min outdoor drive (`36,580` win, 1.48 B ev) | 41.10 | 1.15 (NaN at 135.4 s) | **41.85** (0/36,580 misses, 8.30 W solo, 6.63 ms p50) |

<table>
<tr>
<td width="50%"><img src="assets/fig4_generality_clocks.png" width="100%" alt="Decay cap and rolling horizon across architectures, domains and off-grid schedules"/></td>
<td width="50%"><img src="assets/fig6_jetson_live.png" width="100%" alt="25 W Jetson Orin Nano Super live Sony IMX636 streaming and 20-capture Gen1 Availability AP"/></td>
</tr>
<tr>
<td align="center"><sub>Training-free decay cap and 500 ms rolling horizon across architectures, domains and off-grid schedules.</sub></td>
<td align="center"><sub>25 W Jetson live Sony IMX636 memory stability (65 s, 6.53 ms median, 8.12 W) and 20-capture Gen1 replay.</sub></td>
</tr>
</table>

### 18-Format Matrix and raw-byte conformance

| Audit | OpenEvent result |
| --- | --- |
| 18 event-camera format and layout variants (one call) | **18 of 18** (16 with path or documented argument, +2 with HDF5 layout settings) |
| 495-file reference event-stream audit (12 archive types) | **495 of 495** matched (493 bit-exact, 2 DSEC files after applying stored `t_offset`) |
| Model reproduction from raw recordings (7 detector families) | **25 of 25** released checkpoints within 0.5 AP (25 of 26 configurations) |
| Offline GPU event-grid exactness (66 raw recordings) | **289.2 billion** reference RVT tensor values matched exactly |
| Single-core streaming CPU tensor build (default glibc allocator) | **323 to 1,897** windows/s on 4 of 5 files (16 to 95x real time); within 10% of OpenEB 5.2.0 |
| `openevent.compat.tonic` against Tonic 1.7.0 | **128 of 128** bit-exact parity tests |

<details>
<summary>All 18 format and layout variants</summary>

ATIS (N-MNIST `.bin`) · NumPy `.npy` · NumPy archive `.npz` · AEDAT 2.0 DAVIS240 · AEDAT 2.0 DVS128 · ROS1 bag · text `t x y p` · Event Stream `.es` · Prophesee EVT2 · AEDAT4 · Prophesee EVT2.1 · AEDAT 3.1 DVS128 Gesture · Prophesee EVT3 · Prophesee DAT · HDF5 list layout (Gen1) · HDF5 plain (DSEC) · HDF5 ECF layout (FRED) · Parquet (ASL-DVS)

</details>

<p align="center"><img src="assets/fig5_engine_exactness.png" width="92%" alt="Model reproduction parity, 18-format loading, 495-file audit and single-core streaming throughput"/></p>

## Reproduce the Paper

The paper is *OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment*. [`paper_repro/`](paper_repro/) holds the complete verified source-data bundle (covering Figs. 1 to 6, Supplementary Figs. S1 to S4, Tables 1, 2, S1 to S4, S8 to S10, S18 and S19, plus the official Gen1 `n=470` and 1 Mpx `n=120` test split lists in `splits/`), standalone runnable operators, the `git apply`-verified upstream S5-ViT carry patch and self-test, the SSLA-Det state-carry hook points patch, the offline preregistration verifier, the causal Availability AP selector, and the single-arm streaming decoder benchmark:

```sh
python -B paper_repro/check_sources.py
python -B paper_repro/verification/verify_memory_law.py
python -B paper_repro/operators/discrete_radial_cap.py
python -B paper_repro/operators/mamba2_selective_cap.py
python -B paper_repro/operators/silence_lifetime_probe.py
python -B paper_repro/verification/grade_preregistration.py
python -B paper_repro/verification/availability_scorer.py --selftest
```

See [`paper_repro/README.md`](paper_repro/README.md) for the full directory map.

## Repository Structure

```
crates/          Rust workspace: decoders, codecs, representations, GPU kernels, capture, ROS 2, Python bindings
crates/unievent-py/python/openevent/   the openevent Python package
apps/studio/     Studio, the live viewer
docs/            user guide (mdBook): install, first file, first live capture, guides, migration
examples/        Python quickstarts, ten-line recipes, migration examples
fuzz/            fuzz tests
paper_repro/     standalone operators, upstream patches, offline verifiers, figure source data, test splits
assets/          README figures
```

Changes are in [CHANGELOG.md](CHANGELOG.md), and bundled third-party licenses are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing and Security

Build, test and pull-request steps are in [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Citation

If OpenEvent helps your work, please cite:

```bibtex
@unpublished{sadoun2026openevent,
  title  = {OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment},
  author = {Sadoun, Mohamad Yazan and Sharif, Sarah and Banad, Yaser Mike},
  year   = {2026},
  note   = {INQUIRE Lab, School of Electrical and Computer Engineering, University of Oklahoma, Norman, OK, USA},
  url    = {https://github.com/INQUIRELAB/openevent}
}
```

Machine-readable metadata is in [CITATION.cff](CITATION.cff).

## License

OpenEvent is released under the [Apache License 2.0](LICENSE). Copyright 2026 INQUIRE Lab, University of Oklahoma.
