"""Check what the upstream S5 scan does with prev_state, on the released weights.

usage: python selftest_carry.py <repo_root> <ckpt> <out.json>
Loads every S5 layer of the released checkpoint into the repo's own S5 class and compares, on
random input, (a) one 42-step pass from zero state with (b) two 21-step chunks where the
returned state of chunk 1 is passed as prev_state of chunk 2, and (c) the repo's own
step-by-step forward_rnn recurrence over 42 steps.
"""
import json
import sys

import torch

root, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root + "/RVT")
from models.layers.s5.s5_model import S5  # noqa: E402

torch.manual_seed(0)
sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
res = []
for k in sorted(x for x in sd if x.endswith("s5_block.s5.seq.Lambda")):
    pre = k[: -len("seq.Lambda")]
    P, C = sd[k].shape[0], sd[pre + "seq.D"].shape[0]
    m = S5(C, state_width=P, bidir=False, bandlimit=0.5)
    m.load_state_dict({kk[len(pre):]: v for kk, v in sd.items() if kk.startswith(pre)}, strict=True)
    m.eval()
    N, L = 64, 42
    x = torch.randn(N, L, C)
    with torch.no_grad():
        s0 = m.initial_state(N)
        y_full, _ = m(x, s0)
        y1, st1 = m(x[:, :21], s0)
        y2, st2 = m(x[:, 21:], st1)
        y2_fresh, _ = m(x[:, 21:], s0)
        # explicit step recurrence with the repo's own discretisation (bilinear) and parameters
        from models.layers.s5.s5_model import as_complex
        B_t, C_t = m.seq.get_BC_tilde()
        Lb, Bb = m.seq.discretize(m.seq.Lambda, B_t, torch.exp(m.seq.log_step))
        Lb, Bb, Cc = as_complex(Lb), as_complex(Bb), as_complex(C_t)
        st = torch.zeros(N, P, dtype=torch.complex64)
        ys = []
        for t in range(L):
            u = x[:, t]
            st = Lb * st + u.to(torch.complex64) @ Bb.T
            ys.append((st @ Cc.T).real + m.seq.D * u)
        y_rnn = torch.stack(ys, 1)
    rel = lambda a, b: float((a - b).abs().max() / (b.abs().max() + 1e-12))
    res.append({"layer": pre, "P": P, "C": C,
                "state1_norm_mean": float(st1.abs().pow(2).sum(-1).sqrt().mean()),
                "chunked_carry_vs_full_rel": rel(y2, y_full[:, 21:]),
                "chunked_carry_vs_fresh_rel": rel(y2, y2_fresh),
                "full_vs_rnn_rel": rel(y_full, y_rnn),
                "chunk1_vs_rnn_rel": rel(y1, y_rnn[:, :21])})
summary = {"repo": root, "ckpt": ckpt, "layers": res,
           "carry_equals_unbroken_pass": all(r["chunked_carry_vs_full_rel"] < 1e-4 for r in res),
           "carry_equals_fresh_start": all(r["chunked_carry_vs_fresh_rel"] < 1e-6 for r in res),
           "scan_equals_step_recurrence": all(r["full_vs_rnn_rel"] < 1e-4 for r in res)}
json.dump(summary, open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
