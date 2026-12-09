import math

__all__ = ["NONVISION_RECIPE", "nonvision_eval_streams", "nonvision_stream", "nonvision_training_batch", "preregistered_fill"]

NONVISION_RECIPE = {
    "d_in": 8,
    "d_out": 4,
    "regime_len": 250,
    "kernel_len": 128,
    "filters": {"fast": (3.0, 0.5), "medium": (12.0, 0.15), "slow": (48.0, 0.04)},
    "model": {"layers": 2, "d_model": 64, "d_state": 64, "discretization": "bilinear", "init_tau_steps": (2.0, 5000.0), "init_omega": (0.0, 2.5)},
    "train": {"steps": 700, "batch": 24, "burn_in": 160, "seed_stride": 100000, "lr": 2e-3, "lr_ssm": 1e-4, "ssm_params": ("lam_re", "lam_im", "log_dt"),
              "optimizer": "AdamW", "weight_decay": 0.0, "grad_clip": 1.0, "seeds": (41, 42, 43), "L": (8, 32, 128)},
    "eval": {"batch": 16, "steps": 4000, "seed": 999999, "score_from": 500},
    "detach_control": {"steps": 800, "supervised_last": 1, "L_long": 128, "L_short": 8, "detach_last": 8},
}


def nonvision_stream(batch, length, d_in=8, seed=0, device="cpu"):
    """Inputs ``u`` of shape ``(batch, length, d_in)`` and targets ``y`` of shape ``(batch, length, 4)`` of the synthetic
    multi-timescale causal regression task.

    ``u`` is Gaussian noise (scale 0.7, mean 0.5) plus a Gaussian offset (scale 0.4, mean 0.3) redrawn per channel every
    250 steps. Each target mixes causal damped-cosine filters of the inputs, ``k(l) = exp(-l / tau) cos(f l)`` over 128 lags,
    normalised to unit absolute sum, with ``(tau, f)`` of (3, 0.5), (12, 0.15) and (48, 0.04) steps. All draws come from one
    ``torch.Generator`` on ``device`` seeded with ``seed``, so a seed and device give the same bytes on every call; CPU and CUDA
    generators give different streams, and the published experiments drew theirs on CUDA."""
    import torch
    import torch.nn.functional as F
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(int(seed))
    u = torch.randn((batch, length, d_in), generator=g, device=dev) * 0.7 + 0.5
    seg = NONVISION_RECIPE["regime_len"]
    for s0 in range(0, length, seg):
        shift = torch.randn((batch, 1, d_in), generator=g, device=dev) * 0.4 + 0.3
        u[:, s0:min(length, s0 + seg)] += shift
    k_len = NONVISION_RECIPE["kernel_len"]
    lags = torch.arange(k_len, device=dev, dtype=torch.float32)

    def filt(tau, freq=0.0):
        w = torch.exp(-lags / tau) * (torch.cos(freq * lags) if freq > 0 else 1.0)
        w = w / w.abs().sum()
        u_pad = F.pad(u.transpose(1, 2), (k_len - 1, 0))
        return F.conv1d(u_pad, w.flip(0).view(1, 1, k_len).expand(d_in, 1, k_len), groups=d_in).transpose(1, 2)

    f_fast = filt(3.0, 0.5)
    f_med = filt(12.0, 0.15)
    f_slow = filt(48.0, 0.04)
    y0 = torch.tanh(f_fast[:, :, 0] - f_fast[:, :, 1]) + 0.5 * f_med[:, :, 2]
    y1 = torch.tanh(f_med[:, :, 3] - 0.5 * f_med[:, :, 4]) + 0.5 * f_slow[:, :, 5]
    y2 = torch.sin(f_fast[:, :, 6] + f_med[:, :, 7]) + 0.4 * f_slow[:, :, 0]
    y3 = 0.5 * torch.tanh(f_slow[:, :, 1] - f_slow[:, :, 2]) + 0.5 * f_fast[:, :, 3]
    return u, torch.stack([y0, y1, y2, y3], dim=-1)


def nonvision_training_batch(L, step, seed, device="cpu"):
    """The training batch of optimizer step ``step`` for chunk length ``L`` and training seed ``seed``: a stream of
    ``L + 160`` steps drawn with seed ``seed * 100000 + step``, with the first 160 steps dropped as burn-in."""
    t = NONVISION_RECIPE["train"]
    u, y = nonvision_stream(t["batch"], L + t["burn_in"], seed=seed * t["seed_stride"] + step, device=device)
    return u[:, t["burn_in"]:], y[:, t["burn_in"]:]


def nonvision_eval_streams(device="cpu"):
    """The evaluation streams: 16 streams of 4,000 steps drawn with seed 999999; scores use steps 500 to 4,000."""
    e = NONVISION_RECIPE["eval"]
    return nonvision_stream(e["batch"], e["steps"], seed=e["seed"], device=device)


def preregistered_fill(L):
    """The decay caps set from the chunk length ``L`` alone: ``rho_DC = (L - 1) / (L + 1)``, ``rho_var = sqrt(rho_DC)`` and
    their decay times in steps."""
    if L < 2:
        raise ValueError(f"L must be at least 2, not {L}")
    rho_dc = (L - 1.0) / (L + 1.0)
    rho_var = math.sqrt(rho_dc)
    return {"rho_dc": rho_dc, "rho_var": rho_var, "tau_dc": -1.0 / math.log(rho_dc), "tau_var": -1.0 / math.log(rho_var)}
