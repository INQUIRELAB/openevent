"""Offline verifier for the sealed eight-checkpoint memory-lifetime audit.

Verifies the public seal SHA-256, recomputes Law A / Law B prediction intervals and
Law C regime outcomes for both held-out 1 Mpx checkpoints from figure_data/blind8_audit/,
recomputes exact two-sided permutation Spearman statistics (n=8 and n=5 full supervision),
and verifies the 302 shared-object 1 Mpx sensitivity receipt.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operators"))
from silence_lifetime_probe import eval_regime_rule, exact_spearman  # noqa: E402


def eval_law(law: dict, x_val: float):
    lx = math.log10(x_val)
    yhat = law["intercept"] + law["slope_per_log10_decade"] * lx
    hw = law["t_crit_95_df4"] * law["residual_se_pp"] * math.sqrt(
        1.0 + 1.0 / law["n"] + ((lx - law["xbar_log10"]) ** 2) / law["sxx_log10"]
    )
    return yhat, yhat - hw, yhat + hw


def main() -> None:
    bdir = ROOT / "figure_data" / "blind8_audit"
    pub_json = bdir / "PREREGISTERED_PREDICTION_MODELS_7_8_public.json"
    pub_sha_txt = (bdir / "PREREGISTERED_PREDICTION_MODELS_7_8_public.sha256").read_text(encoding="utf-8").strip()
    got_sha = hashlib.sha256(pub_json.read_bytes()).hexdigest()
    assert got_sha in pub_sha_txt, f"Public seal SHA mismatch: {got_sha}"

    pre = json.loads(pub_json.read_text(encoding="utf-8"))
    grade_ref = json.loads((bdir / "PREREG_GRADE_n8.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((bdir / "blind8_lifetime_audit.csv").open(encoding="utf-8")))
    assert len(rows) == 8

    law_a = pre["fitted_laws_strictly_on_n6"]["law_A_log10_tau50"]
    law_b = pre["fitted_laws_strictly_on_n6"]["law_B_log10_tau50_over_T_reset"]
    held = [r for r in rows if r["role"] == "held-out"]
    assert len(held) == 2

    for r in held:
        tau50 = float(r["tau50_s"])
        t_reset = float(r["T_reset_s"])
        delta = float(r["delta_AP"])
        pa, loa, hia = eval_law(law_a, tau50)
        pb, lob, hib = eval_law(law_b, tau50 / t_reset)
        lc = eval_regime_rule(tau50, t_reset, delta)
        assert lc["passed"], f"Law C failed for {r['checkpoint_id']}"
        assert not (loa <= delta <= hia), f"Expected Law A PI miss for {r['checkpoint_id']}"
        assert lob <= delta <= hib, f"Expected Law B PI containment for {r['checkpoint_id']}"
        print(
            f"  {r['checkpoint_id']}: delta={delta:.2f} | LawA={pa:.2f} [{loa:.2f},{hia:.2f}] (miss) | "
            f"LawB={pb:.2f} [{lob:.2f},{hib:.2f}] (in) | LawC={lc['regime']} PASS"
        )

    taus = [float(r["tau50_s"]) for r in rows]
    ratios = [float(r["tau50_over_T_reset"]) for r in rows]
    deltas = [float(r["delta_AP"]) for r in rows]
    rho_t, p_t = exact_spearman(taus, deltas)
    rho_r, p_r = exact_spearman(ratios, deltas)
    assert abs(rho_t - grade_ref["pooled_spearman_tau50"]["rho"]) < 1e-5
    assert abs(p_t - grade_ref["pooled_spearman_tau50"]["p_exact_two_sided"]) < 1e-5
    assert abs(rho_r - grade_ref["pooled_spearman_ratio"]["rho"]) < 1e-5
    assert abs(p_r - grade_ref["pooled_spearman_ratio"]["p_exact_two_sided"]) < 1e-5

    full_rows = [r for r in rows if r["supervision"] == "full"]
    rho_f, p_f = exact_spearman([float(r["tau50_s"]) for r in full_rows], [float(r["delta_AP"]) for r in full_rows])
    assert abs(rho_f - 0.974679) < 1e-4 and abs(p_f - 0.033333) < 1e-4

    s302 = json.loads((bdir / "shared_302_1mpx_sensitivity.json").read_text(encoding="utf-8"))
    assert s302["n_shared_eligible_objects"] == 302
    assert s302["models"]["sate-1mpx"]["min_retention_R"] >= 0.710
    assert s302["models"]["smamba-1mpx"]["min_retention_R"] >= 0.604
    assert s302["models"]["leod-rvt-s-gen4x0.01_seq-final"]["first_step_le_0p5"] == 2

    print(
        f"PASS grade_preregistration: n=8 rho={rho_t:.6f} (p={p_t:.6f}), "
        f"ratio rho={rho_r:.6f} (p={p_r:.6f}), full-sup n=5 rho={rho_f:.6f} (p={p_f:.6f}), shared_302 OK"
    )


if __name__ == "__main__":
    main()
