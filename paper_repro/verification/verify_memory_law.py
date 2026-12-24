"""Standalone verification of Supplementary Note 5 continuous-time memory law identities.

Checks closed-form L1/L2 gain ratios G1/G2 against exact geometric sums, the 629 slow-mode
gain-envelope CSV, the wall-clock uncertainty identity Phi_tr * (tau50 / T) = ln(2), the
Tustin bilinear disk boundary, and the periodic-reset penalty quadrature scaling.
"""
import csv
import math
import pathlib
import sys
import numpy as np


def G1(kappa: float, phi: float) -> float:
    return kappa if abs(phi) < 1e-12 else (1.0 - math.exp(-kappa * phi)) / (1.0 - math.exp(-phi))


def G2(kappa: float, phi: float) -> float:
    return math.sqrt(kappa) if abs(phi) < 1e-12 else math.sqrt((1.0 - math.exp(-2.0 * kappa * phi)) / (1.0 - math.exp(-2.0 * phi)))


def reset_penalty_closed(tau50: float, T_r: float, T_scene: float = 0.50) -> float:
    gamma = math.log(2.0) / tau50 + 1.0 / T_scene
    T_eff = 1.0 / gamma
    x = T_r / T_eff
    return T_eff * (1.0 - math.exp(-x)) / x


def reset_penalty_quad(tau50: float, T_r: float, T_scene: float = 0.50, n: int = 200000) -> float:
    gamma = math.log(2.0) / tau50 + 1.0 / T_scene
    s_max = 30.0 / gamma
    s = np.linspace(0.0, s_max, n)
    integrand = np.exp(-gamma * s) * np.minimum(1.0, s / T_r)
    trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trap(integrand, s))


def main() -> int:
    L, dt, T = 21, 0.05, 1.05

    # 1. Exact L1 / L2 gain ratios vs direct geometric sums
    cases = [
        ("clamped_60s", 1.0, 1200, 57.142857, 7.559289),
        ("clamped_85m", 1.0, 102480, 4880.0, 69.856997),
        ("ssla_tau_eq_T", math.exp(-dt / T), 102480, 1.581977, 1.075436),
        ("cap_T_over_2", math.exp(-dt / (T / 2.0)), 102480, 1.156518, 1.009287),
        ("cap_0p5s_gen1", math.exp(-dt / 0.50), 102480, 1.139543, 1.007577),
    ]
    for name, r, N, exp_g1, exp_g2 in cases:
        phi = -L * math.log(r)
        kappa = N / L
        g1 = G1(kappa, phi)
        g2 = G2(kappa, phi)
        g1_sum = N / L if abs(r - 1.0) < 1e-12 else (1.0 - r ** N) / (1.0 - r ** L)
        assert abs(g1 - g1_sum) <= 1e-11 * max(1.0, g1_sum), (name, g1, g1_sum)
        assert abs(g1 - exp_g1) < 1e-4 and abs(g2 - exp_g2) < 1e-4, (name, g1, g2)
        print(f"PASS {name:14s}: G1={g1:.4f}x G2={g2:.4f}x")

    # 2. Wall-clock uncertainty identity: Phi_tr * (tau50 / T) == ln(2)
    for tau_w in (0.25, 0.50, 0.525, 1.05):
        phi_w = T / tau_w
        tau50_w = tau_w * math.log(2.0)
        assert abs(phi_w * (tau50_w / T) - math.log(2.0)) < 1e-15
    print(f"PASS wall-clock identity: Phi_tr*(tau50/T) = {math.log(2.0):.6f} (at T/2: tau50 = {0.5*math.log(2.0):.4f}*T)")

    # 3. Tustin Nyquist blind spot check at z = -100
    z = -100.0
    a_tustin = (1.0 + 0.5 * z) / (1.0 - 0.5 * z)
    assert abs(a_tustin - (-49.0 / 51.0)) < 1e-15 and abs(a_tustin) > 0.96
    print(f"PASS Tustin blind spot: z=-100 -> a={a_tustin:.6f} (|a|={abs(a_tustin):.4f} > 0.90)")

    # 4. Periodic-reset penalty law & 1 Mpx / Gen1 scaling vs quadrature
    for tau50, Tr in ((60.0, 1.05), (60.0, 0.25), (0.09, 0.20)):
        c = reset_penalty_closed(tau50, Tr, 0.50)
        q = reset_penalty_quad(tau50, Tr, 0.50)
        assert abs(c - q) < 1e-5, (tau50, Tr, c, q)
    ratio_1mpx_gen1 = reset_penalty_closed(60.0, 0.25, 0.50) / reset_penalty_closed(60.0, 1.05, 0.50)
    ratio_hmnet_smamba = reset_penalty_closed(0.09, 0.20, 0.50) / reset_penalty_closed(60.0, 0.25, 0.50)
    assert abs(ratio_1mpx_gen1 - 1.888) < 0.002 and abs(ratio_hmnet_smamba - 0.1164) < 0.002
    print(f"PASS reset-penalty law: 1Mpx/Gen1={ratio_1mpx_gen1:.3f}x (obs SMamba 6.71/3.51={6.71/3.51:.3f}x), HMNet-L1/SMamba={ratio_hmnet_smamba:.3f}x")

    # 5. Cross-check 629 slow-mode gain-envelope CSV if present alongside repo
    csv_p = pathlib.Path(__file__).resolve().parents[1] / "figure_data" / "fig3b_gain_ratio_envelope.csv"
    if csv_p.is_file():
        rows = list(csv.DictReader(csv_p.open(encoding="utf-8")))
        modes = [r for r in rows if r["group"] == "stable_slow" and r["mode_rank"].isdigit()]
        assert len(modes) == 629, len(modes)
        med60 = float(np.median([float(r["G_60s_over_L21"]) for r in modes]))
        medinf = float(np.median([float(r["G_inf_over_L21"]) for r in modes]))
        assert abs(med60 - 38.3492) < 0.01 and abs(medinf - 65.6889) < 0.01
        print(f"PASS fig3b_gain_ratio_envelope.csv: n=629 slow modes, med60={med60:.2f}x, med_inf={medinf:.2f}x")

    print("ALL_MEMORY_LAW_CHECKS_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
