# Verification and Benchmark Tools

- `grade_preregistration.py`: standalone offline verifier checking the public seal digest (`dcfb9308...`), Law A/B/C outcomes, exact permutation Spearman statistics (`n=8` and `n=5`), and the 302 shared-object 1 Mpx sensitivity receipt in `../figure_data/blind8_audit/`.
- `availability_scorer.py`: standalone causal latest-completed-prediction selector (`t_done <= t_label`) with deterministic `--selftest`.
- `fastap.py`: pooled COCO AP helper (pairs with upstream Prophesee COCO filtering/formatting utilities) supporting paired bootstrap over parent captures.
- `ssla_carry.diff`: unified diff adding `pre_scan`/`post_scan` state-carry hook points to `haohq19/ssla @ 4f6b528e` (hook points only; pair with a carry controller implementing `pre_scan` and `post_scan`).
- `stream_decoder_benchmark.py`: Linux-only single-arm worker and SHA-256 parity script comparing OpenEvent and OpenEB 5.2.0 streaming decoding and reused-buffer CPU histograms under the default glibc allocator (invoked once per arm in alternating order by the caller).
