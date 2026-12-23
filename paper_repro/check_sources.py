"""Offline integrity and headline verification for paper_repro."""
import csv
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent
bad = 0

lines = [l for l in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l.strip()]
listed = set()
for line in lines:
    digest, rel = line.split("  ", 1)
    listed.add(rel)
    p = root / rel
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        print(f"FAIL checksum: {rel}")
        bad += 1

actual = {
    p.relative_to(root).as_posix()
    for p in root.rglob("*")
    if p.is_file() and "__pycache__" not in p.parts and p.name not in ("SHA256SUMS", "check_sources.py")
}
if actual != listed:
    print("FAIL coverage diff:", sorted(actual ^ listed)[:10])
    bad += 1


def js(rel):
    return json.loads((root / rel).read_text(encoding="utf-8"))


def near(a, b, tol=0.01):
    return abs(float(a) - float(b)) <= tol


checks = []


def chk(name, ok, info=""):
    global bad
    checks.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f" | {info}" if info else ""))
    if not ok:
        bad += 1


up = js("figure_data/upstream_s5vit_reproduction.json")
t = up["gen1_test_470_recordings"]
chk(
    "Upstream S5-ViT 46.57 -> 14.65 -> 46.92",
    near(t["pristine_upstream"]["test/AP"] * 100, 46.57)
    and near(t["carried_one_line_fix"]["test/AP"] * 100, 14.65)
    and near(t["carried_plus_legacy_continuous_weight_edit_rho0p90"]["test/AP"] * 100, 46.92),
)

bd = js("figure_data/sslad_eventssm_boundary_audit.json")
ss = bd["ssla_det"]["validation_subset_results"]["arms_AP"]
chk(
    "SSLA-Det boundary 0/360 modes & 34.44 / 30.55 / 36.70",
    bd["ssla_det"]["training_stream_mode_audit"]["modes_outlast_window_seconds"] == 0
    and near(ss["d"], 34.44)
    and near(ss["b"], 30.55)
    and near(ss["c"], 36.70),
)
ev = bd["event_ssm"]
chk(
    "EventSSM boundary 0/576 modes & 96.88 / 97.22%",
    ev["modes_outlast_slice"] == 0 and near(ev["arms"]["b"]["acc_pct"], 96.88) and near(ev["arms"]["c"]["acc_pct"], 97.22),
)

c2 = js("figure_data/carried_state_18k_mixed.json")
chk(
    "18k carried-state 41.36 vs frozen cap 47.19 (+5.83)",
    near(c2["ap"]["mixed_carry_ncr"]["aligned_50ms"]["all"]["AP_470"], 41.36)
    and near(c2["ap"]["ref_released_radial0p5_ncr"]["aligned_50ms"]["all"]["AP_470"], 47.19)
    and near(c2["paired_capture_bootstrap"]["mixed_carry_ncr_minus_ref_released_radial0p5_ncr"]["aligned_50ms"]["all"]["470"]["delta_AP"], -5.83),
)

rvt = js("figure_data/table2_rvts_carry_controls.json")["paired_contrasts"]["rvt_zsL21: reset-free minus chunked"]["470"]
chk(
    "Table 2 RVT-S zero-state L=21 +3.02 [2.50, 3.51]",
    near(rvt["delta_AP"], 3.02) and near(rvt["CI95"][0], 2.50) and near(rvt["CI95"][1], 3.51),
)

g8 = js("figure_data/blind8_audit/PREREG_GRADE_n8.json")
chk(
    "Eight-checkpoint audit Spearman rho=0.946 p=0.0013",
    near(g8["pooled_spearman_tau50"]["rho"], 0.946, 0.001)
    and near(g8["pooled_spearman_tau50"]["p_exact_two_sided"], 0.0013, 0.0001),
)

s302 = js("figure_data/blind8_audit/shared_302_1mpx_sensitivity.json")
chk(
    "1 Mpx 302 shared objects sensitivity",
    s302["n_shared_eligible_objects"] == 302
    and near(s302["models"]["sate-1mpx"]["min_retention_R"], 0.7102, 0.001)
    and near(s302["models"]["smamba-1mpx"]["min_retention_R"], 0.6040, 0.001),
)

m3 = js("figure_data/lane3_multiduration_heldout.json")
caps = [v["max_abs_a_s1_after"] - v["rho_max"] for m in m3["models"].values() for k, v in m["fp64_eval_audit"].items() if "_tau" in k]
chk("3-duration discrete radial FP64 26/26", len(caps) == 26 and max(caps) <= 1e-12)

corr = js("figure_data/corrected_rescoring_values.json")
chk(
    "Mamba-2 2.67 -> 43.34 & SMamba 51.58 vs 48.07",
    near(corr["mamba2"]["aligned_50ms"]["reset_free"], 2.67)
    and near(corr["mamba2"]["aligned_50ms"]["cap_0p5s"], 43.34)
    and near(corr["smamba_gen1"]["reset_free"]["ap"], 51.58)
    and near(corr["smamba_gen1"]["periodic"]["ap"], 48.07),
)

jm = js("figure_data/jetson_replay_20captures_scored.json")["streaming_replay"]["modes"]
chk(
    "Jetson 1x / 4x / 12x replay",
    all(
        near(jm[m][k]["AP"], v)
        for m, k, v in [
            ("m1", "baked_radial0p5", 47.80),
            ("m1", "baked_chunked_reset", 46.87),
            ("m1", "baked_raw_noreset", 17.13),
            ("m2", "baked_radial0p5", 47.99),
            ("m2", "baked_chunked_reset", 46.47),
            ("m2", "baked_raw_noreset", 7.10),
            ("m2x12", "baked_radial0p5", 38.55),
            ("m2x12", "baked_chunked_reset", 37.89),
            ("m2x12", "baked_raw_noreset", 19.79),
        ]
    ),
)


with (root / "figure_data/fig3a_mode_decay_rates.csv").open(encoding="utf-8") as _f:
    _all_3a = list(csv.DictReader(_f))
    _lam = [float(r["x"]) for r in _all_3a if r["label"].startswith("s5vit_s_finetuned_50ms pole_ecdf")]
chk(
    "Fig. 3b 720 learned modes (80 growing, 629 slow stable; 1,440 clean rows)",
    len(_all_3a) == 1440
    and all(r["panel"] == "b" for r in _all_3a)
    and not any("smamba" in r["label"].lower() for r in _all_3a)
    and len(_lam) == 720
    and sum(v > 0 for v in _lam) == 80
    and sum(-1.0 / 1.05 < v <= 0 for v in _lam) == 629,
)

m2_rec = js("figure_data/m2_late_recall_summary.json")
chk(
    "Fig. 4a Mamba-2 late recall (2,489 views: 0.00% -> 78.31%)",
    m2_rec["n_late_views"] == 2489
    and m2_rec["mean_view_recall_reset_free"] == 0.0
    and near(m2_rec["mean_view_recall_cap_0p5s_pct"], 78.31, 0.02),
)

print(f"Summary: {len(lines)} checksums, {sum(checks)}/{len(checks)} headline checks")
print("PASS" if bad == 0 else f"FAILED ({bad})")
sys.exit(1 if bad else 0)
