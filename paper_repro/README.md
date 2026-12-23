# Reproducing the OpenEvent Paper

This directory contains the standalone runnable operators, upstream carry patches and self-tests, offline preregistration verifier, causal availability-AP selector, single-arm streaming decoder benchmark, official test-split lists, and verified figure source data for *OpenEvent: continuous-time event-camera vision from raw sensor bytes to real-time deployment*.

## Quick offline verification

Run all offline integrity and unit checks directly from the repository root:

```sh
python -B paper_repro/check_sources.py
python -B paper_repro/operators/discrete_radial_cap.py
python -B paper_repro/operators/mamba2_selective_cap.py
python -B paper_repro/operators/silence_lifetime_probe.py
python -B paper_repro/verification/grade_preregistration.py
python -B paper_repro/verification/availability_scorer.py --selftest
```

## Directory layout

| Path | Scope | Contents | Paper reference |
| --- | --- | --- | --- |
| `operators/discrete_radial_cap.py` | Standalone | Exact bilinear Tustin discrete radial decay cap and FP64 bound audit | Figs. 1, 3, 4; Table 1; Supp. Note 5 |
| `operators/mamba2_selective_cap.py` | Standalone | Causal Mamba-2 (SSD) temporal layer, selective decay cap, and CPU parity test | Figs. 2a, 4; Table 1; Supp. Notes 2, 5 |
| `operators/silence_lifetime_probe.py` | Standalone | 60 s empty-window silence retention probe, exact permutation Spearman, Law C rule | Fig. 2b; Supp. Note 2; Table S7 |
| `verification/grade_preregistration.py` | Standalone | Offline verifier for the sealed public prediction (`dcfb9308...`), Law A/B/C, Spearman, and 302 shared objects | Fig. 2b; Supp. Note 2; Table S7 |
| `verification/availability_scorer.py` | Standalone | Causal completion-time prediction selector (`t_done <= t_label`) with deterministic self-test | Fig. 6c; Methods; Table S11 |
| `verification/fastap.py` | Pairs with upstream Prophesee COCO helpers | Pooled COCO AP evaluator supporting capture-level paired resampling | Methods; Tables 1, 2, S1--S11 |
| `verification/ssla_carry.diff` | Pairs with `haohq19/ssla @ 4f6b528e` | Unified diff adding `pre_scan`/`post_scan` state-carry hook points to `MosAttention` (hook points only) | Fig. 2a; Table 1; Supp. Note 1 |
| `verification/stream_decoder_benchmark.py` | Linux only; pairs with OpenEvent + OpenEB 5.2.0 | Single-arm worker and SHA-256 parity benchmark for single-core streaming decoding and reused-buffer CPU histograms | Fig. 5d; Fig. S3b,d; Table S14 |
| `upstream_s5vit/` | Pairs with `uzh-rpg/ssms_event_cameras @ 7c871b55` | `git apply`-verified 1-line `diff_carry.patch`, 4-layer `selftest_carry.py`, `score_bins.py`, and `cap_ckpt.py` | Fig. 2a; Table 1; Supp. Note 1 |
| `figure_data/` & `splits/` | Standalone | 38 verified source-data files (36 files in `figure_data/` plus the two official Gen1 and 1 Mpx test split lists in `splits/`) | Figs. 1--6; Supp. Figs. S1--S3 |

Datasets and upstream pretrained checkpoints are obtained from their original authors under their respective licenses. Fine-tuned and control checkpoints with SHA-256 digests accompany the archival Zenodo release planned upon acceptance.
