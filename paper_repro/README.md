# Reproducing the OpenEvent paper

This folder holds the plotted source data for every main and supplementary figure in *OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment*, the official test-split lists its results are scored on, and the Supplementary Note 7 reversal-witness search.

## Check this folder (offline, under a second)

```sh
python paper_repro/check_sources.py
```

It recomputes the SHA-256 of every file listed in [`SHA256SUMS`](SHA256SUMS), flags any unlisted file, then reads the headline values back out of the figure data (Fig. 1b untouched Gen1 46.6 to 14.7 to 47.2 AP and 4/4 to 0/5 to 5/5 real stream, Fig. 3 three-seed 19.01 vs 47.65 AP and 92.64% forward context, Fig. 5 clock-locked Jetson 47.81 / 47.36 / 36.68 AP and live 9-stream fleet 85.2% on time at 32.49 AP, Fig. 6 25/26 parity, 495-file audit and 10.30x / 18.88x streaming, Supplementary Figs. S1–S3 non-vision 9/9, Gen1 all-470 recovery 82.2 to 98.4%, 1 Mpx Note 7 counts 0 / 15 / 0 at 100 to 500 ms, and -22.2 AP silent mismatch) and prints `PASS`. It needs only Python 3.

## Contents

| Path | What it holds |
| --- | --- |
| [`figure_data/fig1_overview_summary.json`](figure_data/fig1_overview_summary.json) | Fig. 1: unified OpenEvent physical-clock pipeline (panel a) and real Gen1 driving proof of slow-mode memory collapse (46.6 to 14.7 AP; 0/5 late) repaired to 47.2 AP (5/5) by a frozen 0.5 s decay cap (panel b) |
| [`figure_data/fig2_overfill_anatomy_values.csv`](figure_data/fig2_overfill_anatomy_values.csv) | Fig. 2: pole growth-rate ECDF, 10 s stream-time AP buckets, gated ConvLSTM control, driven-state traces by pole group |
| [`figure_data/fig3_cause_default_values.csv`](figure_data/fig3_cause_default_values.csv) | Fig. 3: 3-seed L = 11 left-half-plane vs 0.475 s decay floor, 3-seed detach & 20-tensor S5 transplant control, 10-curve vision tau/T plateau |
| [`figure_data/fig4_generality_clocks_values.csv`](figure_data/fig4_generality_clocks_values.csv) | Fig. 4: 6-regime frozen-cap generality (Gen1/1 Mpx S5-ViT-S/B, S4D/ZOH, selective step), off-grid clock gains, 1 Mpx 500 ms rolling horizon |
| [`figure_data/fig5_jetson_edge_values.csv`](figure_data/fig5_jetson_edge_values.csv) | Fig. 5: clock-locked 25 W Jetson FP16 collapse & repair, Jetson query-time window cuts across 4 detectors, live 9-stream mixed fleet |
| [`figure_data/fig6_engine_conformance_values.csv`](figure_data/fig6_engine_conformance_values.csv) | Fig. 6: 26-configuration detector reproduction parity, neutral 495-file reader audit, batched/streaming GPU tensor build & CPU EVT3 seek speed-ups |
| [`figure_data/figS1_horizon_nonvision_values.csv`](figure_data/figS1_horizon_nonvision_values.csv) | Supplementary Fig. S1: fine-tuning window-length sweep (L = 5 to 84) and from-scratch non-vision validation (L = 8, 32, 128; 9/9 wins) |
| [`figure_data/figS2_input_age_stale_values.csv`](figure_data/figS2_input_age_stale_values.csv) | Supplementary Fig. S2: 1 Mpx input-age drop across 8 detectors, Gen1 all-470 query-time recovery, 1 Mpx Note 7 ranking bounds, silence-age recall |
| [`figure_data/figS3_fleet_server_mismatch_values.csv`](figure_data/figS3_fleet_server_mismatch_values.csv) | Supplementary Fig. S3: simulated 12-camera Jetson fleets, single-camera overload propagation, 12 multi-stream server conditions, silent preprocessing mismatches |
| [`splits/gen1_test_470.json`](splits/gen1_test_470.json) | Official Gen1 test split: 470 recordings from 21 parent captures |
| [`splits/1mpx_test_120.json`](splits/1mpx_test_120.json) | Official 1 Mpx test split: 120 recordings from 25 parent captures |
| [`note7/`](note7/) | Supplementary Note 7 exact brackets and track-consistent reversal-witness search, the validation motion calibration `motion_envelope_val.json` and a synthetic self-test |

Each CSV row names the figure panel, plotted series and value, and the corresponding experiment identifier and field. Five Gen1 test recordings come from a capture that also appears in the official train split; they stay in the 470-recording population and are dropped in the 465-recording sensitivity check (`shared_parent_with_train` in the split file).

## Note 7 witness search

`openevent bench --motion-envelope` computes conservative outer brackets by interval arithmetic on box overlap and area. The exact brackets of Supplementary Fig. S2c and Supplementary Table S10 (worst case over the four size corners, best case at five knots, uncapped frame-index AP) and the track-consistent witness search that turns them into certified, reversed or unresolved detector pairs run from [`note7/`](note7/), with the validation calibration used in the paper:

```sh
python -B paper_repro/note7/selftest.py
python -B paper_repro/note7/chord_manski.py --pred-dir PREDICTIONS --data-root ONE_MPX_TEST_LABELS --env paper_repro/note7/motion_envelope_val.json --q p90 --n-clips 120 --out chord_p90_120.json
```

See [`note7/README.md`](note7/README.md) for the two trajectory classes, the calibrated bounds and the expected counts.

## Model Zoo coverage of Supplementary Table S18

Twenty-two Model Zoo cards pin a checkpoint SHA-256. Table S18 scores 26 configurations; the three Gen1 ReYOLOv8 rows and three EvRT-DETR rows (R18 on Gen1, R18 and R50 on 1 Mpx) were scored with the upstream released weights, which have cards listed for completeness (EvRT-DETR) or no Gen1 card (ReYOLOv8).

## Installation and releases

Build OpenEvent `1.0.0` from source in `crates/unievent-py` with `maturin develop --release`. Tagged source and figure-data release archives (plus prebuilt wheels as platform builds are published) are available on the [Releases page](https://github.com/INQUIRELAB/openevent/releases). Upstream detector checkpoints are obtained from the original authors' repositories listed in `openevent.models.info(card).source` and verified locally against each card's pinned SHA-256.

The datasets themselves are not redistributed. Gen1 and 1 Mpx come from Prophesee under their own licenses; the split files list the recording names to score.
