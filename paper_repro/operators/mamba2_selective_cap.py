"""Causal Mamba-2 (SSD) temporal layer with optional selective decay cap.

Implements multi-head scalar-decay state-space duality with physical-time step
scaling, an upper bound tau_cap_steps on per-step decay, sequential parity checks,
and an offline CPU self-test.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Mamba2Core(nn.Module):
    def __init__(self, dim, n_heads=8, d_state=16, dt_min=1e-2, dt_max=1.0, a_min=0.05, a_max=4.0, seed=0):
        super().__init__()
        assert dim % n_heads == 0
        self.C, self.H, self.N, self.P = dim, n_heads, d_state, dim // n_heads
        g = torch.Generator().manual_seed(seed)
        self.in_proj = nn.Linear(dim, dim + 2 * d_state + n_heads, bias=False)
        nn.init.normal_(self.in_proj.weight, std=dim ** -0.5, generator=g)
        dt = torch.exp(torch.rand(n_heads, generator=g) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        a = torch.exp(torch.linspace(math.log(a_min), math.log(a_max), n_heads))
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(n_heads))
        self.out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1e-2 * dim ** -0.5, generator=g)
        self.step_scale = None
        self.batch_scale = None
        self.batch_tau = None
        self.tau_cap_steps = None
        self.diag = None

    def initial_state(self, batch_size=None):
        return torch.zeros((batch_size, self.state_size()), device=self.A_log.device)

    def state_size(self):
        return self.H * self.P * self.N

    def _split(self, u):
        z = self.in_proj(u)
        C, N, H = self.C, self.N, self.H
        xv, Bm, Cm, dtr = z[..., :C], z[..., C:C + N], z[..., C + N:C + 2 * N], z[..., C + 2 * N:]
        delta = F.softplus(dtr + self.dt_bias)
        return xv, Bm, Cm, delta

    def _log_alpha(self, delta, s):
        A = -torch.exp(self.A_log.float())
        dphys = delta * s
        la = dphys * A
        if self.tau_cap_steps is not None:
            la = torch.minimum(la, -s / float(self.tau_cap_steps))
        if self.batch_tau is not None:
            bt = self.batch_tau.to(la.device).float()
            bt = bt.repeat_interleave(la.shape[0] // bt.numel()).reshape(-1, 1, 1)
            la = torch.minimum(la, -s / bt)
        return dphys, la

    def _sched(self, BHW, L, dev):
        if self.batch_scale is not None:
            bsc = self.batch_scale.to(dev).float()
            return bsc.repeat_interleave(BHW // bsc.numel()).reshape(BHW, 1, 1).expand(BHW, L, 1)
        s = self.step_scale
        if s is None:
            return torch.ones(BHW, L, 1, device=dev)
        s = torch.as_tensor(s, device=dev, dtype=torch.float32)
        if s.dim() == 0:
            return s.expand(BHW, L, 1)
        return s.reshape(1, L, 1).expand(BHW, L, 1) if s.dim() == 1 else s.reshape(BHW, L, 1)

    def forward(self, signal, prev_state=None):
        BHW, L, C = signal.shape
        u = signal.float()
        xv, Bm, Cm, delta = self._split(u)
        s = self._sched(BHW, L, u.device)
        dphys, la = self._log_alpha(delta, s)
        H, P, N = self.H, self.P, self.N
        x = xv.reshape(BHW, L, H, P)
        S = torch.cumsum(la, dim=1)
        diff = S[:, :, None, :] - S[:, None, :, :]
        causal = torch.tril(torch.ones(L, L, device=u.device, dtype=torch.bool))
        M = torch.exp(diff.masked_fill(~causal[None, :, :, None], -float("inf")))
        G = torch.einsum("btn,bsn->bts", Cm, Bm)
        W = M * G[..., None] * dphys[:, None, :, :]
        y = torch.einsum("btsh,bshp->bthp", W, x)
        decay_last = torch.exp(S[:, -1:, :] - S)
        Hn = torch.einsum("bsh,bshp,bsn->bhpn", decay_last * dphys, x, Bm)
        if prev_state is not None:
            H0 = prev_state.float().reshape(BHW, H, P, N)
            y = y + torch.exp(S)[..., None] * torch.einsum("btn,bhpn->bthp", Cm, H0)
            Hn = Hn + torch.exp(S[:, -1])[:, :, None, None] * H0
        y = y + self.D.float()[None, None, :, None] * x
        if self.diag is not None:
            self.diag.append(dict(la=la.detach(), hn=Hn.detach().reshape(BHW, -1).norm(dim=1)))
        out = self.out_proj(y.reshape(BHW, L, C))
        return out.to(signal.dtype), Hn.reshape(BHW, -1)

    def step_loop(self, signal, prev_state=None):
        BHW, L, C = signal.shape
        u = signal.float()
        xv, Bm, Cm, delta = self._split(u)
        s = self._sched(BHW, L, u.device)
        dphys, la = self._log_alpha(delta, s)
        H, P, N = self.H, self.P, self.N
        x = xv.reshape(BHW, L, H, P)
        Hs = torch.zeros(BHW, H, P, N, device=u.device) if prev_state is None else prev_state.float().reshape(BHW, H, P, N)
        ys = []
        for t in range(L):
            a = torch.exp(la[:, t])[:, :, None, None]
            Hs = a * Hs + (dphys[:, t][:, :, None, None] * x[:, t][..., None]) * Bm[:, t][:, None, None, :]
            yt = torch.einsum("bhpn,bn->bhp", Hs, Cm[:, t]) + self.D.float()[None, :, None] * x[:, t]
            ys.append(yt)
        y = torch.stack(ys, 1).reshape(BHW, L, C)
        return self.out_proj(y).to(signal.dtype), Hs.reshape(BHW, -1)


def heads_for(dim):
    for h in (8, 6, 4, 3, 2, 1):
        if dim % h == 0 and dim // h >= 8:
            return h
    return 1


def install_mamba2(mdl, d_state=16, seed=0):
    info = []
    for i, stage in enumerate(mdl.backbone.stages):
        blk = stage.s5_block
        dim = blk.attn_norm.normalized_shape[0]
        core = Mamba2Core(dim, n_heads=heads_for(dim), d_state=d_state, seed=seed + i)
        blk.s5 = core
        info.append(dict(stage=i, dim=dim, heads=core.H, head_dim=core.P, d_state=core.N, state_floats=core.state_size()))
    return info


def mamba2_cores(mdl):
    return [m for m in mdl.modules() if isinstance(m, Mamba2Core)]


def parity_test(dev, dim=96, L=21, BHW=64, seed=0):
    torch.manual_seed(seed)
    m = Mamba2Core(dim, n_heads=heads_for(dim), d_state=16, seed=seed).to(dev)
    with torch.no_grad():
        nn.init.normal_(m.out_proj.weight, std=dim ** -0.5)
    x = torch.randn(BHW, L, dim, device=dev)
    h0 = torch.randn(BHW, m.state_size(), device=dev) * 0.5
    res = {}
    for name, cap, sched in (("nominal", None, None), ("cap_tau10steps", 10.0, None), ("sched_x3", None, 3.0),
                             ("irregular", None, torch.rand(L) * 4 + 0.25)):
        m.tau_cap_steps, m.step_scale = cap, sched
        with torch.no_grad():
            yp, hp = m(x, h0)
            yl, hl = m.step_loop(x, h0)
            y2a, h2a = m(x[:, :L // 2], h0) if sched is None or not torch.is_tensor(sched) else (None, None)
        r = dict(y_rel=float((yp - yl).abs().max() / yl.abs().max()), state_rel=float((hp - hl).abs().max() / hl.abs().max()),
                 y_abs=float((yp - yl).abs().max()), state_abs=float((hp - hl).abs().max()))
        if y2a is not None:
            with torch.no_grad():
                y2b, h2b = m(x[:, L // 2:], h2a)
            r["chunk_split_y_rel"] = float((torch.cat([y2a, y2b], 1) - yl).abs().max() / yl.abs().max())
            r["chunk_split_state_rel"] = float((h2b - hl).abs().max() / hl.abs().max())
        res[name] = r
    m.tau_cap_steps, m.step_scale = None, None
    m.zero_grad(set_to_none=True)
    y, _ = m(x, h0)
    (y * torch.randn_like(y)).sum().backward()
    grads = {n: float(p.grad.abs().sum()) if p.grad is not None else 0.0 for n, p in m.named_parameters()}
    res["grads_abs_sum"] = grads
    worst = max(max(v for k, v in r.items() if k.endswith("_rel")) for r in res.values() if isinstance(r, dict) and "y_rel" in r)
    res["worst_rel"] = worst
    res["pass"] = bool(worst <= 1e-5 and all(g > 0 for g in grads.values()))
    return res


if __name__ == "__main__":
    res = parity_test("cpu", dim=32, L=11, BHW=8)
    assert res["pass"], res
    print("PASS mamba2_selective_cap selftest: worst_rel=", res["worst_rel"])
