# PREDICTION: SSLA-Det small, carried state on Gen1 validation (written before arm b is run or read)

**2026-12-17 11:54 CST: DOES NOT COLLAPSE. Predicted retention (arm b carried AP / arm d reset AP, same recordings) = 0.93, error factor 1.1 (0.85 to 1.0). Collapse is pre-defined as retention below 0.70.**

Nothing from arm b, c, d or e exists at writing time. Arm a has not run either. The validation archive has not been downloaded. This file is not edited after arm b is read.

## Inputs

- Weights: released `small.ckpt` (SSLA-S, the paper's default model). 20,334,402 B, sha256 `1c6c048aa3bfae0b90a5d3828b30ae81589a1f0a139995f181c1ca5d9b174b8d`. Epoch 39, step 90,160. Its ModelCheckpoint monitored `val/loss`, so Gen1 val was used for monitoring, not for training (`s1_prereg/oe_l4_s1/ckpt_meta.json`).
- Training-sequence duration: `window_size: 0.1` s in `configs/train_cfg_gen1_s.yaml` and `test_cfg_gen1_s.yaml`. Every training sample is one 0.1 s window before a label, starting from zero state (`dataset/gen1.py:190-192`, `ops/common/scan.py:33`).
- Event statistics: 24 Gen1 TRAINING recordings, evenly spaced over the sorted list of the 1,459 complete recordings in the public UZH `train.tar` (fetched by byte-range reads), 1,296 label windows of 0.1 s each, no augmentation. No validation or test data was used. List: `s1_prereg/oe_l4_s1/train_sample.json`.
- Run: Colab T4 session `oe-l4-3` (attempts `oe-l4-1` and `oe-l4-2` failed on a device bug and an out-of-memory error in my statistics hook; logs in `logs/`). Script: `scripts/stats_prereg.py`. Outputs: `s1_prereg/oe_l4_s1/prereg_stats.json`, `mode_table.csv` (360 rows), `weight_gate_bounds.json`.

## What the memory is, and what a decay cap can act on

Each MosAttention layer keeps one state vector per spatial patch: `h_i = g_i * h_{i-1} + v_i` with `g_i = sigmoid(g_proj(x_i))` per channel (`layers/mos_attention.py:111-120`). The index `i` counts **events at that patch**, not time. Two consequences:

1. The decay per event depends on the input, so its time constant cannot be read from the weights alone. The weights bound the gate (table below), but the bound reaches 1.0 in 7 of 8 layers, so the weights alone permit unbounded memory. The actual memory length needs event statistics, which I took from training recordings only.
2. A patch that receives no events does not decay at all. In a carried stream, a patch that goes quiet keeps its state until its next event, however long the silence. No training sample contained more than 0.1 s of silence-hold. This is the one route to stale memory that the statistics below do not measure.

Decay cap used in arm c, fixed here: tau_cap = 0.5 x 0.1 s = **50 ms** (the paper's rule, no sweep). It acts on the gate of every event: `g_i <- min(g_i, exp(-(t_i - t_prev)/tau_cap))`, where `t_prev` is the time of the previous event at the same patch, carried across windows. Within a burst of events (in-patch gaps of about 1 to 7 ms) it rarely binds. After a silence it wipes the stale state. It needs the training config and the stream's own timestamps. It needs no weights and no data statistics.

## Overfill statistics (from `prereg_stats.json`)

Definitions per mode (layer, channel), 360 modes in total:
- `n_tau` = -1 / mean(log g): the per-event time constant, in events (geometric-mean gate).
- N = mean number of events per active patch in one 0.1 s training window, per layer.
- A mode **outlasts the training sequence** if n_tau > N. In seconds, it does so if n_tau x (mean in-patch inter-event interval) > 0.1 s.

| Layer | Hidden | Gate range the weights allow (g_max over channels) | Observed g, median of channel medians | n_tau median / max (events) | N mean / top-10% mean (events per patch per window) | Modes outlasting (events / seconds) |
|---|---|---|---|---|---|---|
| 0 | 12 | 0.5 exactly (g_proj output is constant) | 0.500 | 1.44 / 1.44 | 5.1 / 19.3 | 0 / 0 |
| 1 | 12 | 0.988 to 0.999998 (exact sup) | 0.872 | 3.26 / 12.5 | 20.6 / 107 | 0 / 0 |
| 2 | 24 | up to 1.000000 (loose box bound) | 0.487 | 1.26 / 1.87 | 13.7 / 70.6 | 0 / 0 |
| 3 | 24 | 0.9956 to 0.99994 (exact sup) | 0.805 | 3.34 / 9.46 | 13.7 / 70.6 | 0 / 0 |
| 4 | 48 | 1.000000 (loose box bound) | 0.713 | 2.21 / 5.81 | 13.0 / 62.8 | 0 / 0 |
| 5 | 48 | 0.99988 to 1.000000 (exact sup) | 0.698 | 2.44 / 6.52 | 13.0 / 62.9 | 0 / 0 |
| 6 | 96 | 1.000000 (loose box bound) | 0.758 | 2.28 / 12.1 | 13.9 / 58.1 | 0 / 0 |
| 7 | 96 | 1.000000 (exact sup) | 0.672 | 1.54 / 7.01 | 13.9 / 58.1 | 0 / 0 |

- **Modes that outlast the training sequence: 0 of 360**, by events and by seconds. The S5-ViT reference has 629 of 720.
- **Slowest mode / training-sequence duration: 0.87 in events** (layer 6, 12.1 events against a mean of 13.9 events per window) **and 0.83 in seconds** (layer 6, 82.9 ms against 100 ms). The EventSSM reference is 646 ms against an 881 ms slice (0.73).
- Patch-level check: for 17 of 360 modes, the median patch keeps more than 1/e of its state over a whole training window. This is because the median active patch sees only 3 to 8 events per window.
- The largest observed gate (99.9th percentile, any channel) is 0.99993, in layer 7. The learned gates use a small part of the range the weights allow.
- Steady state in a long stream versus the state at the end of a training window: with g = 0.87 and N = 13 events, the ratio is 1/(1 - g^N), about 1.2. Carried state therefore cannot pile up far beyond what training produced.

## Call

On the overfill account, SSLA-Det sits with EventSSM, not with S5-ViT. Its learned per-event decay forgets within about 1.5 to 12 events. No mode outlasts a training window. The steady-state magnitude is close to the in-window magnitude. I predict **no collapse**.

I predict a small loss rather than none, because of the silence-hold route above. Sparse patches (1 to 3 events in the readout window) start from state left by earlier activity. Training never showed them that. Point prediction: **retention 0.93** (carried AP about 7% below reset), error factor 1.1. Cap arm c: within 1.5 AP of arm d. Context arm e (reset plus cap): within 0.5 AP of arm d.

## Pre-registered protocol details (fixed before any validation data is read)

- Arm a: the authors' `Trainer.validate` path on Gen1 val. Anchor: within 1.0 AP of the paper's SSLA-S validation mAP of 0.335 (arXiv 2603.06228v4, Tables 5 to 8). If the anchor fails, the lane stops.
- Streams: each 60 s validation file is one recording, processed in time order. Readout windows are exactly the authors' windows [ts - 0.1 s, ts]. The gaps between them are split into pieces of at most 0.1 s. Arms b, c and d score the same samples: arm a's valid set restricted to the recordings run.
- Subset rule, decided on speed only: the stream arms run on every k-th validation recording (sorted names). k is the smallest integer for which the estimated (b + c) stream time is at most 8 h at arm a's measured window rate (`scripts/run_s2.py`). Arm d and arm a are also scored on that same subset.
- Scoring: the authors' COCO evaluation code (copied verbatim into `g_common.coco_stats`). Arms run in the order d, b, c, e.
