"""Exact discrete radial decay cap for diagonal bilinear Tustin S5 layers.

At elapsed step dt_phys_s, rescales any nominal Tustin multiplier exceeding
exp(-dt_phys_s / tau_s) radially to |a_k| = exp(-dt_phys_s / tau_s), keeping its
phase and nominal step-wise Tustin input gain b_k unchanged.
"""
import math
from typing import Tuple

import torch


def bilinear_tustin_params(
    lam_complex: torch.Tensor,
    log_step: torch.Tensor,
    step_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute nominal Tustin per-step multipliers a_k and step-wise input gain scales b_k."""
    dt = step_scale.unsqueeze(-1) * torch.exp(log_step).view(1, 1, -1)
    half = 0.5 * dt * lam_complex.view(1, 1, -1)
    inv = 1.0 / (1.0 - half)
    a = inv * (1.0 + half)
    b_scale = inv * dt
    return a, b_scale


def apply_discrete_radial_cap(
    a: torch.Tensor,
    dt_phys_s: torch.Tensor,
    tau_s: float,
) -> torch.Tensor:
    """Cap discrete multiplier magnitudes radially: |a_capped| <= exp(-dt_phys_s / tau_s)."""
    if tau_s <= 0.0:
        raise ValueError("tau_s must be positive")
    rho = torch.exp(-dt_phys_s / float(tau_s))
    mag = a.abs().clamp_min(1e-300 if a.dtype == torch.complex128 else 1e-30)
    scale = torch.clamp(rho / mag, max=1.0)
    return a * scale


def verify_fp64_radial_bound(
    lam_complex: torch.Tensor,
    log_step: torch.Tensor,
    tau_s: float,
    step_s: float = 0.05,
) -> dict:
    """Verify the radial bound in FP64 across all modes of an S5 layer."""
    lam64 = lam_complex.detach().to(torch.complex128)
    dt64 = torch.exp(log_step.detach().to(torch.float64)).reshape(-1)
    half = 0.5 * dt64 * lam64
    a_nom = (1.0 + half) / (1.0 - half)
    rho = math.exp(-step_s / float(tau_s))
    a_cap = apply_discrete_radial_cap(
        a_nom, torch.tensor(step_s, dtype=torch.float64, device=a_nom.device), tau_s
    )
    max_after = float(a_cap.abs().max().item())
    return {
        "tau_s": float(tau_s),
        "step_s": float(step_s),
        "rho_max": rho,
        "max_abs_a_before": float(a_nom.abs().max().item()),
        "max_abs_a_after": max_after,
        "excess": max_after - rho,
        "pass": bool(max_after <= rho + 1e-12),
    }


def selftest() -> None:
    lam = torch.complex(
        torch.tensor([0.05, -1e-4, -100.0, -0.2, -5.0], dtype=torch.float64),
        torch.tensor([0.1, 0.02, 0.0, 1.5, 0.3], dtype=torch.float64),
    )
    log_step = torch.zeros(5, dtype=torch.float64)
    audit = verify_fp64_radial_bound(lam, log_step, tau_s=0.5, step_s=0.05)
    assert audit["pass"], f"FP64 radial bound failed: {audit}"
    a_nom = (1.0 + 0.5 * lam[2]) / (1.0 - 0.5 * lam[2])
    assert abs(a_nom) > 0.96, "Expected Tustin persistence |a| > 0.96 for z = -100"
    assert audit["max_abs_a_after"] <= math.exp(-0.05 / 0.5) + 1e-12
    print("PASS discrete_radial_cap selftest:", audit)


if __name__ == "__main__":
    selftest()
