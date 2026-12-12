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
<a href="#18-format-matrix">18-Format Matrix</a> ·
<a href="#reproduce-the-paper">Reproduce the Paper</a> ·
<a href="#citation">Citation</a>
</p>

<img src="assets/fig1_overview.png" width="100%" alt="OpenEvent overview: raw sensor streams, parallel GPU tensors, continuous-time memory and real-time 25 W edge serving on one physical clock"/>

</div>

OpenEvent is one event-camera suite for the whole path a detector takes: it reads raw bytes from 18 event-camera format and layout variants through one call, hands events to PyTorch, NumPy or JAX without a copy, runs a pinned model zoo through a single causal `step()` call, and serves the same models on files, live sensors and ROS 2 topics against a physical-time deadline. A native Rust core does the decoding; the Python package is `openevent`.

## Why OpenEvent

**Benchmarks hide a memory failure.** The released S5-ViT detection protocol resets state-space memory about once a second (every 21 windows of 50 ms), whereas RVT runs reset-free. A real camera never resets. Take the resets away and untouched released S5-ViT-S falls from **46.6 to 14.7 AP** (and a matched 50 ms fine-tune falls from **48.1 to 15.5 AP**) on the official Gen1 test split (470 recordings).

**A half-sequence default fixes it.** Training on sequences of `L` steps leaves slow modes that the resets were hiding. Capping every discrete pole near half the native training sequence,

<p align="center"><b>ρ<sub>DC</sub> = (L − 1) / (L + 1)</b>, &nbsp; with time constant &nbsp; <b>τ* ≈ LΔ/2</b> &nbsp; (half the training sequence, step Δ)</p>

is a strong half-sequence default. A 0.5 s training-free decay cap restores **47.2 AP** on unchanged released weights (**48.8 AP** on the matched fine-tune) with zero resets, and on a clock-locked 25 W Jetson Orin Nano Super the 0.5 s decay cap runs reset-free at **47.81 AP** against 46.87 AP with resets.

**One saved input recipe carries it end to end.** The same recipe decodes 18 format variants, builds the exact tensors released checkpoints were trained on, and drives zero-copy GPU kernels, so the number you measure offline is the number you get on the board.

<table>
<tr>
<td width="50%"><img src="assets/fig2_overfill_anatomy.png" width="100%" alt="Removing benchmark resets collapses S5-ViT-S accuracy on Gen1"/></td>
<td width="50%"><img src="assets/fig3_cause_default.png" width="100%" alt="Strict stability still collapses; forward context drives recovery; half the training sequence hits the plateau"/></td>
</tr>
<tr>
<td align="center"><sub>Removing periodic memory resets collapses linear state-space accuracy (Gen1, 470 recordings).</sub></td>
<td align="center"><sub>Strict stability alone still fails; capping decay near half the training sequence repairs frozen models.</sub></td>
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

The release profile uses fat LTO, so the first build takes several minutes. The [x86 Linux guide](docs/src/getting-started/install-x86.md) and [Jetson guide](docs/src/getting-started/install-jetson.md) list the native prerequisites. Tagged source and reproduction releases (plus prebuilt wheels as platform builds are published) live on the [Releases page](https://github.com/INQUIRELAB/openevent/releases). The Python distribution is named `event-vision-sdk`; you import `openevent`.

**Extras.** Quote the name so the shell does not read the brackets, for example `pip install -e ".[zoo]"` from `crates/unievent-py`:

| Extra | Adds |
| --- | --- |
| `[torch]` | PyTorch tensors through DLPack |
| `[zoo]` | everything the model zoo needs (PyTorch, torchvision, hydra-core, einops, SciPy, pycocotools, h5py) |
| `[datasets]` | dataset readers (h5py, hdf5plugin, py7zr, Pillow) |
| `[train]` | detector training and COCO scoring |
| `[tonic]` | Tonic itself, for side-by-side checks against `openevent.compat.tonic` |
| `[polars]`, `[pyarrow]`, `[duckdb]` | table exports |

## 60-Second Quickstart

Every snippet below runs on the recording that ships inside the wheel, so nothing needs downloading.

### 1. Open any format, hand it to PyTorch, NumPy or JAX without a copy

```python
import numpy as np
import openevent as oe

rec = oe.open(oe.sample_evt3_path())          # format detected from the bytes
ev = rec.read()
print(len(ev), int(ev["t"][-1]))              # 28300 499888

vox = np.from_dlpack(oe.represent(ev, "voxel_grid", bins=5, output="dlpack"))
print(vox.shape, vox.dtype)                   # (5, 240, 304) float32

x = np.from_dlpack(oe.to_dlpack(ev, "x"))     # a read-only view of the decoder's memory
print(x.dtype, x.flags.writeable)             # uint16 False
```

`torch.from_dlpack(...)` and `jax.dlpack.from_dlpack(...)` take the same objects. On the bundled file, the whole snippet runs well under a second.

### 2. Keep your Tonic pipeline, drop the per-event loops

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

`openevent.compat.tonic` follows the Tonic 1.7 API and reproduces Tonic 1.7.0 outputs bit for bit on 128 of 128 test cases. See the [Tonic migration guide](docs/src/migration/tonic.md).

### 3. Model zoo and datasets with saved input descriptions

```python
import openevent as oe

print(len(oe.models.list()))                  # 25 model cards
card = oe.models.info("openevent-anytime-rvt-s-gen1")
print(card.sensor_wh, card.classes)           # (304, 240) ('car', 'pedestrian')
print(oe.datasets.list())                     # ['1mpx', 'dsec', 'dsec-det', 'dvsclean', 'fred', 'gen1', 'm3ed']
```

Cards cover RVT (T, S, B), S5-ViT (S, B), LEOD, SAST, EvRT-DETR, ReYOLOv8, SATE and the two OpenEvent Anytime detectors on Gen1, 1 Mpx, PEDRo and eTraM. Each card stores the input description its weights were trained on; 22 cards pin a checkpoint SHA-256 and load directly. Three EvRT-DETR cards (R18 on Gen1, R18 and R50 on 1 Mpx) carry no pinned digest and are listed for completeness, and ReYOLOv8 has cards only for PEDRo; the three Gen1 ReYOLOv8 rows and those three EvRT-DETR rows of Supplementary Table S18 were scored with the upstream released weights. With the `[zoo]` extra and a weight bundle under `~/.cache/openevent/bundles` (or `$OPENEVENT_BUNDLES`), a detector loads, checks its SHA-256 and runs causally:

```python
model = oe.models.load("openevent-anytime-rvt-s-gen1", device="cuda")
for w in oe.stream("drive.raw", window_ms=50):
    detections = model.step(w, w.t_end_us - w.t_start_us, t_end_us=w.t_end_us)
```

For Anytime cards (`clock="anytime"`), `step` takes the elapsed time since the previous window so the same weights run at any clock. Released fixed-clock cards (`clock="fixed"`, including the four released S5-ViT cards) strictly validate their published 50 ms clock by default and keep their published chunk-reset cadence (21 windows on Gen1, 10 on 1 Mpx) under `streaming="published"`. Calling `oe.models.cap_s5_radial_poles(model, tau_s=0.5)` caps every discrete pole in place and switches those resets off; passing `allow_offgrid=True` also unlocks arbitrary positive step intervals (`10 ms`, `150 ms`, irregular sparse overload), rescaling each layer's discrete poles for the elapsed step while keeping nominal input gain fixed. Upstream detector checkpoints are obtained from the original repositories named in `card.source` (placed under `~/.cache/openevent/bundles/<card>/weights.pt`) and verified locally against `card.weights_sha256` before loading; tagged source and source-data archives live on the [Releases page](https://github.com/INQUIRELAB/openevent/releases).

### 4. Live streams, serving and the physical-clock benchmark

```python
import openevent as oe

for w in oe.stream(oe.sample_evt3_path(), window_ms=50, max_windows=2):
    print(w)    # EventWindow(raw #0 [0, 50000) us, 2800 events, handoff 0 us, dropped 0)
```

`oe.stream` reads files, shared-memory rings from a live sensor (`shm://<port>`), recorded ROS 2 bags (`.mcap`, `.db3`) and live ROS 2 topics (`ros2://...`). `oe.serve(model, cameras, policy="bit-deficit", deadline_ms=50)` schedules many cameras against one deadline and reports latency, on-time share and dropped windows per camera.

```sh
openevent info "$(python -c 'import openevent; print(openevent.sample_evt3_path())')"
openevent formats
openevent bench --help
```

`openevent bench --model M1,M2 --dataset gen1 --clock jetson25w` runs causal replay on a modeled device and reports COCO AP with partial-identification bounds; its JSON and Markdown outputs are byte-identical on repeat runs. With `--motion-envelope` it computes conservative outer brackets by interval arithmetic on box overlap and area from a centre-acceleration and log-size-rate bound. The exact four-corner and five-knot brackets of Supplementary Fig. S2c and Supplementary Table S10 and the search for track-consistent reversal witnesses are not part of `openevent bench`; they live in [`paper_repro/note7/`](paper_repro/note7/) with the validation calibration `motion_envelope_val.json`. On all 120 official 1 Mpx test recordings with validation-calibrated 90th-percentile motion bounds, that search reverses all 15 detector orderings (0 certified / 15 reversed / 0 unresolved) at 100 to 500 ms label intervals under the chord-centred Class 1 witnesses, and at 200 to 500 ms under the piecewise-smooth Class 2 witnesses. More examples: [`examples/python/`](examples/python/), [`examples/ten_lines/`](examples/ten_lines/), [`examples/recipes/`](examples/recipes/).

Reset-free memory controls for S5 detectors live in `openevent.models`: `cap_s5_radial_poles(model, tau_s=0.5, allow_offgrid=True)` caps every discrete pole at `|a| <= exp(-dt/tau)` without touching the input coupling (and enables off-grid step sizes on fixed-clock S5 cards), and `RollingHorizonS5` integrates each mode over the last `T` of elapsed time with closed-form taps on any clock. `openevent.bench.nonvision_stream` generates the synthetic multi-timescale regression streams used to test the decay cap away from vision.

## Key Benchmarks

COCO AP on official test splits. Every number below traces to a figure source file in [`paper_repro/figure_data/`](paper_repro/figure_data/).

### Continuous-streaming memory and 25 W edge deployment

| Setting | Baseline | OpenEvent |
| --- | --- | --- |
| Gen1 S5-ViT-S, 470 recordings, resets removed | 15.54 (50 ms-trained, no resets) · 48.13 with resets | **48.77** 0.5 s decay cap on unchanged weights · **48.90** Anytime |
| Gen1 RVT-S, 470 recordings, 10 ms clock | 42.39 (50 ms-trained) | **43.69** Anytime, ZOH-Cap step |
| Clock-locked 25 W Jetson Orin Nano Super (918 MHz), S5-ViT-S, 20 held-out Gen1 captures, 1× / 4× / 12× replay | 46.87 / 45.03 / 36.86 with resets · 17.16 / 14.91 / 14.41 without | **47.81 / 47.36 / 36.68** 0.5 s decay cap · **47.72 / 47.58 / 37.42** trained decay limit, both without resets |
| Gen1 twelve-camera fleets (12 fleets, 144 clips), 4× speed, measured Jetson timing, S5 decay cap | 30.17 full batch (0.17% on time) | **31.42** capped uniform · **32.87** Bit-Deficit |
| Live 9-stream Jetson fleet, 30 s, RVT-T 1 Mpx, 11,604 common labels | 25.99 full batch · 30.78 uniform | **32.49** Bit-Deficit, 85.2% of windows on time |
| 1 Mpx S5-ViT-S, 120 recordings, 50 ms aligned | 46.6 (periodic resets) | **48.0** 500 ms rolling horizon |
| 1 Mpx S5-ViT-B, 120 recordings, 50 ms aligned | 47.8 (periodic resets) | **48.8** 500 ms rolling horizon |
| 1 Mpx S5-ViT-S / S5-ViT-B, 4× irregular overload | 31.9 / 31.9 (periodic resets) | **35.8 / 34.8** 500 ms rolling horizon |

On the same unchanged 1 Mpx weights, the rolling horizon beat periodic-reset inference in all eight model and clock comparisons. In the twelve-camera fleets, Bit-Deficit beats full batching by 2.70 / 2.68 / 2.21 AP for the S5 decay-cap, trained-limit and Anytime arms (paired 95% intervals above zero). Capped uniform scheduling isolates the share that comes from capping the batch (1.25 / 2.09 / 1.95 AP); the remaining priority share over capped uniform (1.44 / 0.59 / 0.26 AP) has intervals that include zero. Under fleet starvation, Anytime leads the static rules by 2.7 to 3.4 AP. In the live 9-stream fleet, Bit-Deficit adds 6.50 AP over full batching (8 of 8 cameras) and 1.70 AP over uniform round robin (7 of 8 cameras), and ties event-count priority (−0.21 AP).

<p align="center"><img src="assets/fig5_jetson_edge.png" width="90%" alt="Clock-locked 25 W Jetson Orin Nano Super serving: reset-free S5 accuracy and multi-camera Bit-Deficit scheduling"/></p>

### 18-Format Matrix

One-call loading with the exact event count, across 18 event-camera format and layout variants (19 files). A variant passes when one call returns exactly the reference event count.

| Variants loaded (of 18) | **OpenEvent** | EventCV 1.0.14 |
| --- | :---: | :---: |
| One call with the documented argument | **16** | 8 |
| Plus the HDF5 plugin or library environment setting | **18** | 10 |

In an earlier run of the same matrix, evlib loaded 7, OpenEB 5, Tonic 2 and dv-processing 1 of the 18 variants.

<details>
<summary>All 18 variants</summary>

ATIS (N-MNIST `.bin`) · NumPy `.npy` · NumPy archive `.npz` · AEDAT 2.0 DAVIS240 · AEDAT 2.0 DVS128 · ROS1 bag · text `t x y p` · Event Stream `.es` · Prophesee EVT2 · AEDAT4 · Prophesee EVT2.1 · AEDAT 3.1 DVS128 Gesture · Prophesee EVT3 · Prophesee DAT · HDF5 list layout (Gen1) · HDF5 plain (DSEC) · HDF5 ECF layout (FRED) · Parquet (ASL-DVS)

</details>

### Raw-byte infrastructure

| Workload | OpenEvent result |
| --- | --- |
| Raw EVT3 to official RVT detector tensors, Gen1 | **15.2×** tuned OpenEB 5.2.0 (paired median), **28×** less GPU memory |
| Same, 1 Mpx native and 2× downsampled | **17.0× and 20.6×**, **86× and 91×** less GPU memory |
| Streaming tensor build against OpenEB 5.2.0 HAL CPU decode plus GPU histogram (ratio of medians, shared GPU) | **10.30×** Gen1 (7 recordings in sequence), **18.88×** 1 Mpx native |
| Seek into compressed EVT3 (decoder-state index) | up to **19.9×** |
| OESTORE6 lossless archive, 11 benchmark recordings | smaller than row-grouped `xz -9e` on **11 of 11** files |
| Fused AVX-512 operator chains, warm filtering | **3–5×** the fastest serial comparator, bit-exact |
| `openevent.compat.tonic` against Tonic 1.7.0 | **128/128** bit-exact; 38–66× filtering, 18–45× voxel speed |
| DLPack handoff to PyTorch, NumPy and JAX | **0.32–0.41 µs**, read-only pages, zero copies |

The detector-tensor kernel matches every official RVT tensor cell exactly and stays under 1 GiB of GPU memory.

<p align="center"><img src="assets/fig6_engine_conformance.png" width="90%" alt="Model reproduction, bit-exact reader conformance and raw-byte kernel speed against OpenEB"/></p>

## Reproduce the Paper

The paper is *OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment*. [`paper_repro/`](paper_repro/) holds the source data behind every main and supplementary figure (Figs. 1–6 and Supplementary Figs. S1–S3), the official Gen1 (470 recordings) and 1 Mpx (120 recordings) test split lists, and the Supplementary Note 7 reversal-witness search ([`paper_repro/note7/`](paper_repro/note7/)). One offline command checks the checksums and the headline numbers:

```sh
python paper_repro/check_sources.py
```

See [`paper_repro/README.md`](paper_repro/README.md) for the contents and the Note 7 search.

## Repository Structure

```
crates/          Rust workspace: decoders, codecs, representations, GPU kernels, capture, ROS 2, Python bindings
crates/unievent-py/python/openevent/   the openevent Python package
apps/studio/     Studio, the live viewer
docs/            user guide (mdBook): install, first file, first live capture, guides, migration
examples/        Python quickstarts, ten-line recipes, migration examples
fuzz/            fuzz tests
paper_repro/     figure source data, official test splits, checksum and headline verifier, Note 7 witness search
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
