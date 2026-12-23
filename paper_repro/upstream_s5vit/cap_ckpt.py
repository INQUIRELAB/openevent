"""Write a decay-capped copy of a released S5-ViT checkpoint (no retraining).

Applies the continuous-time decay edit (rho_max=0.9, eps=1e-3):
Re(Lambda) <- min(Re(Lambda), ln(rho_max)/dt_base - eps) with dt_base = exp(log_step),
so every mode's per-window decay |exp(dt_base*Lambda)| <= rho_max = 0.9, i.e. memory time
constant <= -50 ms / ln(0.9) = 0.475 s at 50 ms windows. Imaginary parts, B, C, D, log_step
and every other tensor are copied bit-for-bit.

usage: python cap_ckpt.py <in.ckpt> <out.ckpt> <audit.json> [rho_max] [eps]
"""
import hashlib
import json
import math
import sys

import torch

src, dst, audit = sys.argv[1], sys.argv[2], sys.argv[3]
rho = float(sys.argv[4]) if len(sys.argv) > 4 else 0.9
eps = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["state_dict"]
rows, changed_other = [], 0
for k in list(sd.keys()):
    if not k.endswith("seq.Lambda"):
        continue
    pre = k[: -len("Lambda")]
    lam = sd[k].clone()
    dt = torch.exp(sd[pre + "log_step"].float())
    re = lam[:, 0].float().clone()
    bound = math.log(rho) / dt - eps
    new_re = torch.minimum(re, bound)
    n_cl = int((new_re < re).sum())
    a_before = torch.exp(dt * re).max().item()
    a_after = torch.exp(dt * new_re).max().item()
    # bilinear magnitude actually used by the upstream discretisation
    lc = torch.complex(new_re, lam[:, 1].float())
    half = 0.5 * dt * lc
    bil = ((1 + half) / (1 - half)).abs().max().item()
    lc0 = torch.complex(re, lam[:, 1].float())
    half0 = 0.5 * dt * lc0
    bil0 = ((1 + half0) / (1 - half0)).abs().max().item()
    lam[:, 0] = new_re.to(lam.dtype)
    # float32 bilinear magnitude exactly as upstream discretize_bilinear computes it
    l32 = torch.complex(lam[:, 0], lam[:, 1]); h32 = 0.5 * dt * l32
    mag32 = ((1 / (1 - h32)) * (1 + h32)).abs()
    l32b = torch.complex(re, lam[:, 1]); h32b = 0.5 * dt * l32b
    mag32b = ((1 / (1 - h32b)) * (1 + h32b)).abs()
    sd[k] = lam
    rows.append({"key": k, "n_modes": int(re.numel()), "n_clamped": n_cl, "n_re_pos_before": int((re > 0).sum()),
                 "n_bilinear_mag_ge1_before_fp32": int((mag32b >= 1).sum()), "n_bilinear_mag_ge1_after_fp32": int((mag32 >= 1).sum()),
                 "max_zoh_mag_before": a_before, "max_zoh_mag_after": a_after,
                 "max_bilinear_mag_before": bil0, "max_bilinear_mag_after": bil})
torch.save(ck, dst)
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
out = {"src": src, "src_sha256": h(src), "dst": dst, "dst_sha256": h(dst), "rho_max": rho, "eps": eps,
       "n_s5_layers": len(rows), "n_modes_total": sum(r["n_modes"] for r in rows),
       "n_clamped_total": sum(r["n_clamped"] for r in rows),
       "n_re_pos_before_total": sum(r["n_re_pos_before"] for r in rows),
       "n_bilinear_mag_ge1_before_fp32": sum(r["n_bilinear_mag_ge1_before_fp32"] for r in rows),
       "n_bilinear_mag_ge1_after_fp32": sum(r["n_bilinear_mag_ge1_after_fp32"] for r in rows), "layers": rows}
json.dump(out, open(audit, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "layers"}))
