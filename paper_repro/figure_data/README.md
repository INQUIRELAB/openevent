# OpenEvent source data

This folder holds the source measurements for Figures 1 to 6, Supplementary Figures S1 to S4, and the primary statistical tables (`tables/` and `tables_primary_values.csv`). `SHA256SUMS` covers every other file here and in the subfolders. To check them, run `sha256sum -c SHA256SUMS` from this folder.

## Files by display item

| Display | Measurement files |
|---|---|
| Figure 1 | `fig1_overview_summary.json` and `tracka_solo_capped_summary.json`. `gen1_hero_strip_receipt.npz` holds the driving frames. `gen1_hero_strip_receipt.json` names the recording and the display threshold. |
| Figure 2a, Tables 1, S2 | `fig2a_reset_audit_values.csv`, `corrected_rescoring_values.json`, `tables_primary_values.csv`, and, for SSLA-Det, `sslad_eventssm_boundary_audit.json`. An empty interval means that the comparison is a point estimate. |
| Figure 2b, Table S7 | `blind8_audit/`, described below. |
| Figure 2c,d, Table S1 | `fig2cd_overfill_anatomy_values.csv` and `tables_primary_values.csv`. |
| Table 2, Supplementary Note 1 | `carried_state_18k_mixed.json` holds the 18,000-step half-streaming retraining with working memory: AP by schedule and stream time, paired intervals and stability audits. `table2_rvts_carry_controls.json` holds the released and zero-state fine-tuned RVT-S paired contrasts. The folder `tables/` holds one CSV per table for Tables 1, 2, S1 to S4 and S8 to S10 (plus `tables/note1_cap_vs_limit_24.csv` and `tables/ranking_rule_smamba_mamba2.csv`), listing every printed result with its unrounded value, source receipt and SHA-256 digest. `tables_primary_values.csv` holds further primary measurements behind Tables 1, 2 and S1 to S3 with exact rule labels. `corrected_rescoring_values.json` also records the earlier 6,000-step all-streaming run (`44.60` vs `44.01` AP without box border clamping). `upstream_s5vit_reproduction.json` holds the runs inside the released S5-ViT repository before and after the one-line correction. `sslad_eventssm_boundary_audit.json` holds the frozen SSLA-Det prediction (`blind8_audit/PREDICTION_SSLA_e3100624.md`), mode counts and all SSLA-Det and EventSSM conditions. |
| Figure 3, Tables 1, S3, S4 | `fig3a_mode_decay_rates.csv` (Fig. 3b 720-mode decay rates; filename retained for compatibility), `fig3b_gain_ratio_envelope.csv` (single-mode bounded-drive gain ratio $G(N,L;r)=(1-r^N)/(1-r^L)$ across all 629 slow stable modes plus exact $T/2$ bound), `fig3_cause_default_values.csv` (Fig. 3c--e; `plotted` marks directly plotted rows), `lane2_lhp_forward_context.json` and `lane3_multiduration_heldout.json`. Normalized curves in Fig. 3e use $(\mathrm{AP}-\mathrm{AP}_{\mathrm{reset\text{-}free}})/(\mathrm{AP}_{\mathrm{periodic}}-\mathrm{AP}_{\mathrm{reset\text{-}free}})$; field names ending in `AP_465_normalized` denote this formula applied to the stored `AP_465` values. |
| Figure 4, Tables 1, S3, S8, S9 | `fig4_generality_clocks_values.csv` (Fig. 4b--d; `plotted` marks directly plotted rows and `panel=supp_control` marks the supplementary input-adaptive rows), `m2_frames.npz`, `m2_late_recall_summary.json`, `corrected_rescoring_values.json` and `lane3_etram_nondriving.json`. |
| Figure 5a, Table S16 | `fig5_26config_manifest.csv` lists all 26 detector configurations (25 released checkpoints; SAST-CB reuses SAST-base weights) with recording counts, evaluator, confidence/NMS thresholds (SAST/SAST-CB scored at confidence 0.01), published AP, unrounded OpenEvent AP, checkpoint SHA-256, `public_registry_status` (`19` direct pinned public cards, `1` pinned alias, `3` public cards with external weights, `3` research-harness checkpoints), and `public_registry_id`. `fig5_engine_values.csv` holds the plotted values. |
| Figure 5b,c, Table S17 | `fig5_engine_values.csv` also holds layout loading and file outcomes. PASS counts files whose ordered event tuples are identical. The two DSEC files marked OFFSET agree after applying the time offset stored in the file. OpenEvent read 495 files: 493 exact and 2 with that offset. Other libraries were tested on 493 distinct files. |
| Figures 5d, S3b,d, Table S14 | `lane4b_streaming_decoders_default_malloc.json`. In `results`, `dec` is decoding alone and `cpur` is decoding into a reused tensor. Each ratio divides the OpenEvent median windows per second by the OpenEB median. `cpu` is a separate control with fresh allocation. |
| Figure 6b, Table S12 | `tracka_solo_capped.json` and `tracka_paired_3arms.json` contain every window; the matching summary files give timing, state magnitude and power. `capped_periodic` resets the capped state every 21 steps. The solo run supplies the latency and board power in the figure. |
| Figure 6c, Table S11 | `jetson_replay_20captures_scored.json`, described below. |
| Figure S1, Tables S4, S5 | `figS1_horizon_nonvision_values.csv`, `lane3_multiduration_heldout.json` and `lane3_discrete_vs_continuous_26arms.csv`. |
| Figure S2, Table S10 | `figS2_stale_recall_values.csv` holds all 57 recall rows for Table S10 and Fig. S2 (including the `0.50 s cap` row, `1.0-5.0 s`, `>5.0 s`, overall recall, `plotted` flags, and per-bin object counts for the fifth-event age proxy: `2,265` of `328,849` objects, `0.69%`, with `<5` events in the prior `1 s`). |
| Figure S3a, Table S15 | `figS3_swap.csv`. |
| Figure S3c,e | `figS3_reader_and_seek_values.csv`. |
| Figure S4, Table S18 | `figS4_chained_85min_values.csv`, `figS4d_tuned_resets_values.csv`, and `chained_85min_and_tuned_resets_summary.json` (85.4 min Gen1 and 13.2 min 1 Mpx continuous chains, 3-way 1.0 s gap controls, external gated and E-RAFT controls, causal magnitude saturation control, and validation-tuned reset sweeps). |
| Table S19 (30.5 min Jetson) | `jetson_30min_outdoor_summary.json` (real 25 W Jetson Orin Nano Super 30.5 min outdoor Gen1 replay, 36,580 windows, 5 min solo power runs, official Availability AP and on-board copy-synchronization audit). |

`splits/` contains the official Gen1 and 1 Mpx test lists.

## Memory-lifetime audit (`blind8_audit/`)

- `blind8_lifetime_audit.csv` and `.json`: memory lifetime and reset cost of the eight checkpoints (six used for the fit, two graded after the prediction was sealed).
- `blind8_retention_curves.csv`: the full 60 s retention curve `retention_R` (`R(j)`) and the number of eligible objects for every checkpoint.
- `PREREGISTERED_PREDICTION_MODELS_7_8_public.json`: public copy of the sealed prediction. Only local file paths are redacted. The SHA-256 digest of the original sealed file is `34faaca789bf5c546a3ff51d8d1b3ca8de7fe5072161836625b0174aefac73c1` (the unredacted original file is available to editors and referees upon request). The adjacent `.sha256` file gives the digest of the public copy.
- `PREDICTION_SSLA_e3100624.md`: verbatim copy of the frozen SSLA-Det boundary prediction sealed before running the checkpoint (SHA-256 `e3100624ab63...`).
- `FAILED_WEIGHTS_ONLY_FORECAST_c0f20575_public.json`: path-redacted summary of the failed eight-model weights-only forecast (original sealed digest `c0f205750905...`) that motivated moving to the behavioural memory-lifetime measurement.
- `PREREG_GRADE_n8.json`: the grade against the sealed criteria.
- `shared_302_1mpx_sensitivity.json`: post-hoc shared-object sensitivity check across the 302 common eligible objects of the three 1 Mpx checkpoints.

Setting. All eight checkpoints have bounded or gated temporal memory, and each ran in its own published evaluation code on precomputed validation HDF5 arrays. `T_reset` is an imposed reference reset schedule, not a verified training reset count.

Timing. The prediction was sealed at 14:35 UTC on 22 December 2026. Unscored full-split SATE inference predictions on 1 Mpx had finished on the remote compute server before the seal. Two local diagnostic smoke checks from 21 December, one on two recordings and one on a three-recording batch, had recorded clock and batch parity, Jacobian spectral radii (1.38-1.44) and numerical differences between batched and single execution, including during a 60 s silence rollout; the attestation line inside the sealed file does not mention them. No AP score, silence half-life or full-split graded output existed or was inspected locally for either later-graded model before the seal. Both models were scored and archived locally only after the seal (SATE graded at 14:58 UTC, SMamba at 17:04 UTC), and SMamba inference ran entirely after the seal. The sealed file is reproduced unchanged apart from redacted local paths.

Protocol clarification. A note on conditional predictions in the sealed file says "zero ground-truth labels". This was shorthand for zero ground-truth AP or detection accuracy scores computed or inspected. Validation object boxes and classes located the tracked objects when memory was copied, identically across all eight checkpoints before and after the seal.

## Three-duration decay-cap sweep (`lane3_multiduration_heldout.json`, `lane3_discrete_vs_continuous_26arms.csv`)

Three strict-stability models (L = 10, 21, 60) were scored on 465 parent-disjoint Gen1 test recordings from 20 parent captures. The cap is the exact discrete rule |a| = min(|a|, exp(-dt/tau)). For all 26 capped conditions the JSON records the largest multiplier after capping (`max_abs_a_s1_after`) and the bound (`rho_max`); they agree to within 64-bit rounding. `lane3_discrete_vs_continuous_26arms.csv` pairs all 26 discrete-cap conditions against the prior continuous-time decay limit (+0.041 to +0.441 AP on 26/26 conditions). Intervals use 1,000 paired draws over captures.

## Jetson replay (`jetson_replay_20captures_scored.json`)

Results sit under `streaming_replay`. The mode keys are `m1` (real time), `m2` (fourfold speed) and `m2x12` (twelvefold speed). `protocol.cohort` lists the 20 captures.

| Key | Meaning |
|---|---|
| `baked_radial0p5` | compiled 0.5 s cap for the nominal 50 ms step, no resets (Figure 6c) |
| `baked_chunked_reset` | uncapped model with resets every 21 updates (Figure 6c) |
| `baked_raw_noreset` | uncapped model without resets (Figure 6c) |
| `baked_radial0p5_fixed50` | compiled cap with a fixed 50 ms input window |
| `baked_floor_only` | model trained with the 0.475 s decay limit, no cap at inference |
| `radial0p5_unbaked`, `chunked_reset_unbaked` | cap or resets with coefficients recomputed for each elapsed gap |

The paired contrasts use the same capture draws for both conditions. Compute differences from the recorded values before rounding.
