# Supplementary Note 7: track-consistent reversal witnesses

This folder runs the search behind Supplementary Fig. S2c and Supplementary Note 7: for every ordered pair of six released 1 Mpx detectors, it asks whether sparse labels certify the nominal ranking, or whether some label trajectory consistent with the annotated anchors and a validation-calibrated motion bound reverses it.

`openevent bench --motion-envelope` computes conservative outer brackets for each detector by interval arithmetic on box overlap and area (`event_vision_sdk/_coco_ap.py::_iou_bounds`, at most 100 detections per frame). This folder reproduces the exact brackets of Supplementary Fig. S2c and Supplementary Table S10 (worst case over the four size corners, best case at five knots, uncapped frame-index AP) and runs the track-consistent witness search; neither is part of `openevent bench`.

## Files

| File | What it does |
| --- | --- |
| `chord_manski.py` | main search: marginal brackets, Class 1 and Class 2 witnesses, certified / reversed / unresolved counts per label interval |
| `run_manski_exact.py` | exact 5-knot may/must IoU bounds and COCO AP from hit prefixes, used by `chord_manski.py` |
| `selftest.py` | synthetic self-test, no data needed |

When a detection has equal IoU with two labels, the scorer matches the earlier label; the brackets are outer bounds under either tie rule.

## Trajectory classes

Anchors are each track's own raw 60 Hz labels nearest `mT`, within 8.5 ms, so the actual anchor gap `Δ_m = t_{m+1} − t_m` stays within one label frame of the interval `T`. Brackets and witnesses use the same anchors and the same chord.

- **Class 1, chord-centred.** On each interval the box centre is `c(t) = ℓ_c(t) + s · A_90 (t − t_m)(t_{m+1} − t) / 2` with `|s| ≤ 1` per track, interval and axis, so `|c''| ≤ A_90` inside each interval. Each interval has its own arch, so the centre velocity can jump at the anchors; Class 1 bounds acceleration per interval, not across anchors. Log width and height follow `ℓ_logw(t) + q · γ_rem · min(t − t_m, t_{m+1} − t)` with `γ_rem = max(0, γ_90 − |μ|)` for chord slope `μ`, so `|d log w / dt| ≤ γ_90` wherever the anchors themselves change size no faster than `γ_90`. Where they change faster, the size radius is zero.
- **Class 2, piecewise smooth.** Anchor velocity is the mean of the two adjacent chord slopes when the anchors allow a junction with `|c''| ≤ A_90` on both sides; there the path has velocity continuity. Each interval mixes two bang-bang profiles with switch times in closed form. At junctions that fail this feasibility rule each side keeps its own chord slope, so the velocity jumps there. Class 2 is piecewise smooth, not globally continuously differentiable.

`A_90` and `γ_90` are 90th-percentile centre-acceleration and log-size-rate bounds per class, calibrated on annotated 1 Mpx validation recordings that are disjoint from the test split. Every witness box lies inside its marginal bracket by construction, so a certified pair can never be reversed; the run asserts zero contradictions.

## Result on the 120 official 1 Mpx test recordings (p90 bounds)

Certified / reversed / unresolved, out of 15 ordered pairs:

| Label interval | Class 1 | Class 2 |
| ---: | :---: | :---: |
| 50 ms | 7 / 7 / 1 | 7 / 6 / 2 |
| 100 ms | 0 / 15 / 0 | 0 / 11 / 4 |
| 200 ms | 0 / 15 / 0 | 0 / 15 / 0 |
| 250 ms | 0 / 15 / 0 | 0 / 15 / 0 |
| 500 ms | 0 / 15 / 0 | 0 / 15 / 0 |

Class 1 reversal margins are 0.19–5.97, 4.65–11.35, 6.16–12.73 and 7.08–14.44 AP at 100, 200, 250 and 500 ms. The plotted values are in [`../figure_data/figS2_input_age_stale_values.csv`](../figure_data/figS2_input_age_stale_values.csv).

## Usage

The search reads prediction pickles (one subfolder per detector under `--pred-dir`: `rvt-t-1mpx`, `rvt-s-1mpx`, `rvt-b-1mpx`, `s5vit-s-1mpx-v2`, `s5vit-b-1mpx-v2`, and `leod-rvt-s-1mpx-v2`, one `<recording>.pkl` per test recording, each with per-frame `gt` and `pred` arrays), the raw `<recording>_bbox.npy` label files of the official 1 Mpx test split, and a motion-envelope JSON with a `kin_eval_grid` block of per-class, per-quantile bounds. The calibration used in the paper ships here as [`motion_envelope_val.json`](motion_envelope_val.json). Its 90th-percentile validation bounds, in pixels per second squared on the 640x360 evaluation grid (x / y) and per second for log size, are pedestrian 447.77 / 237.47 and 1.533, two-wheeler 456.03 / 251.34 and 1.373, and car 398.02 / 172.40 and 1.078.

```sh
python -B paper_repro/note7/selftest.py

python -B paper_repro/note7/chord_manski.py \
    --pred-dir PREDICTIONS --data-root ONE_MPX_TEST_LABELS --env paper_repro/note7/motion_envelope_val.json \
    --q p90 --n-clips 120 --ts 50,100,200,250,500 --classes 1,2 --workers 16 --out chord_p90_120.json
```

Add `--nocap` to drop the ln 1.4 cap on the size radius. The full 120-recording run takes about 30 minutes on 20 CPU cores and needs a Linux host (it uses `fork` worker pools). The self-test needs only NumPy and finishes in seconds.
