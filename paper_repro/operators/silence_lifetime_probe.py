"""Reference implementation of the 60 s empty-window silent memory lifetime probe.

Computes pooled retained detection confidence R(j), linearly interpolated half-life
tau_50 (right-censored at 60 s), exact two-sided permutation Spearman rank correlation,
and the prespecified Law C conditional regime check.
"""
import itertools
import math
from typing import Dict, Sequence, Tuple

import numpy as np


def compute_retention_curve(
    s_carried: np.ndarray,
    s_blank: np.ndarray,
    threshold: float = 0.1,
) -> Tuple[np.ndarray, int]:
    """Compute pooled confidence retention R(j) over objects with s_carried[:, 0] >= threshold."""
    s = np.asarray(s_carried, dtype=np.float64)
    b = np.asarray(s_blank, dtype=np.float64)
    assert s.shape == b.shape and s.ndim == 2
    keep = s[:, 0] >= threshold
    n_elig = int(keep.sum())
    if n_elig == 0:
        return np.zeros(s.shape[1], dtype=np.float64), 0
    num = np.maximum(0.0, s[keep] - b[keep]).sum(axis=0)
    den = float(s[keep, 0].sum())
    return num / den, n_elig


def compute_tau50(
    retention: np.ndarray,
    dt_sec: float,
    max_sec: float = 60.0,
) -> Tuple[float, bool]:
    """First time R(j) reaches 0.5 (linearly interpolated), right-censored at max_sec."""
    r = np.asarray(retention, dtype=np.float64)
    if r[0] <= 0.5:
        return 0.0, False
    for j in range(1, len(r)):
        if r[j] <= 0.5:
            frac = (r[j - 1] - 0.5) / max(r[j - 1] - r[j], 1e-12)
            t = (j - 1 + frac) * dt_sec
            return min(float(t), float(max_sec)), False
    return float(max_sec), True


def _midranks(v: Sequence[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    out = np.empty_like(arr)
    for i, a in enumerate(arr):
        out[i] = float(np.sum(arr < a)) + (float(np.sum(arr == a)) + 1.0) / 2.0
    return out


def exact_spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Exact two-sided permutation Spearman rank correlation with midranks for ties."""
    rx = _midranks(x)
    ry = _midranks(y)
    mx, my = rx.mean(), ry.mean()

    def _corr(a, b):
        return float(np.sum((a - mx) * (b - my)) / math.sqrt(np.sum((a - mx) ** 2) * np.sum((b - my) ** 2)))

    obs = _corr(rx, ry)
    ge = tot = 0
    for perm in itertools.permutations(ry):
        tot += 1
        if abs(_corr(rx, np.asarray(perm))) >= abs(obs) - 1e-12:
            ge += 1
    return obs, ge / tot


def eval_regime_rule(tau50_s: float, t_reset_s: float, delta_ap: float) -> Dict[str, object]:
    """Evaluate the prespecified conditional regime boundary (Law C)."""
    if tau50_s <= t_reset_s:
        return {"regime": "short_memory", "passed": bool(delta_ap <= 1.20)}
    if tau50_s >= 4.0 * t_reset_s:
        return {"regime": "strong_long_memory", "passed": bool(delta_ap >= 2.00)}
    if tau50_s >= 2.0 * t_reset_s:
        return {"regime": "long_memory", "passed": bool(delta_ap >= 1.50)}
    return {"regime": "transitional", "passed": bool(0.50 <= delta_ap <= 2.50)}


def selftest() -> None:
    t = np.arange(1201, dtype=np.float64) * 0.05
    s = np.vstack([0.8 * np.exp(-t / (2.0 / math.log(2.0))), 0.6 * np.exp(-t / (2.0 / math.log(2.0)))])
    b = np.zeros_like(s)
    r, n_elig = compute_retention_curve(s, b)
    tau50, censored = compute_tau50(r, dt_sec=0.05)
    assert n_elig == 2 and not censored and abs(tau50 - 2.0) < 0.01, (tau50, censored)
    taus = [0.089917, 0.099464, 0.387625, 4.853452, 16.406180, 55.789900, 60.0, 60.0]
    deltas = [0.530412, -0.518864, 0.823365, 3.269906, 2.667519, 3.427936, 7.0782, 6.7096]
    rho, p = exact_spearman(taus, deltas)
    assert abs(rho - 0.946125) < 1e-4 and abs(p - 0.00129) < 1e-4, (rho, p)
    print(f"PASS silence_lifetime_probe selftest: tau50={tau50:.4f}s, n=8 rho={rho:.6f}, p={p:.6f}")


if __name__ == "__main__":
    selftest()
