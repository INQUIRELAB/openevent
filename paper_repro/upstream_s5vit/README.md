# Upstream S5-ViT Reproduction (`uzh-rpg/ssms_event_cameras` @ `7c871b55`)

Reproduces the silent state-carry bug in `RVT/models/layers/s5/s5_model.py` (line 62, `apply_ssm`), which discards `prev_state` at every chunk boundary in both training and evaluation.

- `diff_carry.patch`: unified diff verified with `git apply --check` against commit `7c871b55`.
- `selftest_carry.py`: compares one 42-step pass, two 21-step carried chunks, and step-by-step recurrence across all four S5 layers on released weights.
- `score_bins.py`: evaluates overall AP and 10 s stream-time AP bins with the upstream Prophesee COCO evaluator.
- `cap_ckpt.py`: applies the continuous-time decay edit to a saved checkpoint (`46.92 AP` on Gen1 test, distinct from the frozen discrete radial cap `47.19 AP` in `../operators/discrete_radial_cap.py`).
