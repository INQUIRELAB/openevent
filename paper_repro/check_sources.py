import csv
import hashlib
import json
import pathlib
import sys
from decimal import ROUND_HALF_UP, Decimal

root = pathlib.Path(__file__).resolve().parent
bad = 0
lines = [l for l in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l.strip()]
for line in lines:
    digest, rel = line.split(None, 1)
    path = root / rel
    if not path.is_file():
        print(f"MISSING  {rel}")
        bad += 1
        continue
    ok = hashlib.sha256(path.read_bytes()).hexdigest() == digest
    print(f"{'OK      ' if ok else 'MISMATCH'} {rel}")
    bad += not ok
listed = {l.split(None, 1)[1] for l in lines}
for path in sorted(p for d in ("figure_data", "splits", "note7") for p in (root / d).rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts):
    rel = path.relative_to(root).as_posix()
    if rel not in listed:
        print(f"UNLISTED {rel}")
        bad += 1
print(f"{len(lines) - bad}/{len(lines)} listed files match" if bad else f"{len(lines)}/{len(lines)} listed files match")


def rows(name):
    with (root / "figure_data" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def val(name, label, panel=None):
    hits = [r for r in rows(name) if r.get("label") == label and (panel is None or r["panel"] == panel)]
    if len(hits) != 1:
        raise KeyError(f"{name}: {len(hits)} rows for {label!r}")
    return hits[0]["value"]


checks = []


def check(desc, got, want):
    global bad
    ok = got == want
    checks.append(ok)
    print(f"{'OK      ' if ok else 'MISMATCH'} {desc}: {got} (expected {want})")
    bad += not ok


def r(x, nd):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP))


try:
    f1 = json.loads((root / "figure_data/fig1_overview_summary.json").read_text(encoding="utf-8"))
    pb = f1["panel_b"]
    check("Fig. 1b untouched released S5-ViT-S Gen1 resets -> no reset -> 0.5 s cap",
          (r(pb["gen1_470_released_periodic_resets_AP"], 1),
           r(pb["gen1_470_released_no_reset_AP"], 1),
           r(pb["gen1_470_released_0p5s_cap_AP"], 1)),
          ("46.6", "14.7", "47.2"))
    check("Fig. 1b real Gen1 driving strip early / late unreset / late capped",
          (pb["early_detected"], pb["late_no_reset_detected"], pb["late_0p5s_cap_detected"], r(pb["late_norm_ratio_vs_capped"], 1)),
          ("4/4", "0/5", "5/5", "8.2"))

    F2 = "fig2_overfill_anatomy_values.csv"
    check("Fig. 2b matched 50 ms-trained Gen1 resets -> no reset -> all capped",
          (r(val(F2, "finetuned_periodic_resets whole_AP_470"), 1),
           r(val(F2, "finetuned_reset_free whole_AP_470"), 1),
           r(val(F2, "finetuned_all_modes_cap_0p5s whole_AP_470"), 1)),
          ("48.1", "15.5", "48.8"))

    F3 = "fig3_cause_default_values.csv"
    check("Fig. 3a 3-seed L=11 left-half-plane vs 0.475 s decay floor",
          (r(val(F3, "No-reset AP stability-only mean"), 2), r(val(F3, "No-reset AP trained decay limit mean"), 2)),
          ("19.01", "47.65"))
    check("Fig. 3b 3-seed forward-context & S5-block transplant shares (%)",
          (r(val(F3, "forward_context_share_pct mean"), 2), r(val(F3, "s5_transplant_share_pct mean"), 2)),
          ("92.64", "92.57"))
    check("Fig. 3c tau/T = 0.5 minimum normalised AP across 10 vision curves",
          r(val(F3, "operational near-half default min normalised AP"), 3), "1.004")

    F5 = "fig5_jetson_edge_values.csv"
    check("Fig. 5b clock-locked Jetson radial cap 1x/4x/12x",
          tuple(r(val(F5, f"0.5 s decay cap {m} AP"), 2) for m in ("1x", "4x", "12x")), ("47.81", "47.36", "36.68"))
    check("Fig. 5b clock-locked Jetson floor-only 1x/4x/12x",
          tuple(r(val(F5, f"trained decay limit {m} AP"), 2) for m in ("1x", "4x", "12x")), ("47.72", "47.58", "37.42"))
    check("Fig. 5d live 9-stream Bit-Deficit on time (%) and common-label AP",
          (r(val(F5, "Priority + cap on-time %"), 1), r(val(F5, "Priority + cap common-label deadline AP"), 2)),
          ("85.2", "32.49"))
    check("Fig. 5d Bit-Deficit minus full batch / uniform (AP)",
          (r(val(F5, "Priority + cap - Full batch | deadline dAP"), 2), r(val(F5, "Priority + cap - Uniform cap | deadline dAP"), 2)),
          ("6.50", "1.70"))

    F6 = "fig6_engine_conformance_values.csv"
    check("Fig. 6a published detectors reproduced within 0.5 AP", val(F6, "configs_within_0p5_AP"), "25")
    check("Fig. 6b OpenEvent reader audit (total / exact / declared offset)",
          (val(F6, "OpenEvent total_files"), val(F6, "OpenEvent exact_matches"), val(F6, "OpenEvent declared_offset_dsec")),
          ("495", "493", "2"))
    check("Fig. 6c streaming vs OpenEB 5.2.0 HAL + GPU histogram, Gen1 / 1 Mpx",
          (r(val(F6, "streaming gen1_multi speedup_vs_OpenEB"), 2),
           r(val(F6, "streaming mpx_native speedup_vs_OpenEB"), 2)),
          ("10.30", "18.88"))
    check("Fig. 6b format coverage (exact-count variants of 18)",
          (val(F6, "format_coverage_openevent_documented_arg"), val(F6, "format_coverage_openevent_hdf5_env")),
          ("16", "18"))

    FS1 = "figS1_horizon_nonvision_values.csv"
    check("Supplementary Fig. S1d non-vision fill-cap wins of 9", val(FS1, "fill_cap_wins_of_9"), "9")

    FS2 = "figS2_input_age_stale_values.csv"
    rec = [float(r_["value"]) for r_ in rows(FS2) if r_["label"].endswith("Gen1 ALL recovery_pct")]
    check("Supplementary Fig. S2b Gen1 all-470 query recovery (%) over 7 detectors",
          (len(rec), r(min(rec), 1), r(max(rec), 1)), (7, "82.2", "98.4"))
    check("Supplementary Fig. S2c 1 Mpx Class 1 at 50 ms certified/reversed/unresolved",
          tuple(val(FS2, f"Class 1 (p90 cap) 50 ms {k}") for k in ("certified", "reversed", "unresolved")), ("7", "7", "1"))
    for t in (100, 200, 250, 500):
        check(f"Supplementary Fig. S2c 1 Mpx Class 1 at {t} ms certified/reversed/unresolved",
              tuple(val(FS2, f"Class 1 (p90 cap) {t} ms {k}") for k in ("certified", "reversed", "unresolved")), ("0", "15", "0"))

    FS3 = "figS3_fleet_server_mismatch_values.csv"
    check("Supplementary Fig. S3a 12-camera S5 radial: full batch / capped uniform / Bit-Deficit",
          tuple(r(val(FS3, f"S5 0.5 s decay cap {k} AP"), 2) for k in ("Full batch", "Uniform cap", "Priority + cap")),
          ("30.17", "31.42", "32.87"))
    check("Supplementary Fig. S3d maximum silent mismatch loss (AP)",
          r(val(FS3, "1Mpx_RVT-B allon delta_AP"), 1), "-22.2")
except (KeyError, ValueError, OSError) as e:
    print(f"MISSING  headline value: {e}")
    bad += 1

print(f"{sum(checks)}/{len(checks)} headline values match")
print(f"FAILED: {bad} problem(s)" if bad else "PASS")
sys.exit(1 if bad else 0)
