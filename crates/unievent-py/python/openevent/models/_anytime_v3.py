import math
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NOMINAL_US = 50_000


def rate_histogram(x, y, p, t, end_us, width_us, height, width, bins=10, cap=10.0, rate_bin_us=5000):
    out = np.zeros((2 * bins, height, width), dtype=np.float16)
    if len(t) == 0:
        return out
    w = max(1, int(width_us))
    t0 = int(end_us) - w
    bn = np.clip(((t - t0) * bins) // w, 0, bins - 1)
    plane = height * width
    idx = (p * bins + bn) * plane + y * width + x
    cnt = np.bincount(idx, minlength=2 * bins * plane)[:2 * bins * plane].reshape(2 * bins, height, width)
    sc = np.full(bins, rate_bin_us / (w / bins), dtype=np.float64).astype(np.float32)
    sc = np.concatenate([sc, sc])
    out[:] = np.minimum(cap, cnt.astype(np.float32) * sc[:, None, None]).astype(np.float16)
    return out


class CenteredFiLM(nn.Module):
    def __init__(self, n_in, n_out, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, cond):
        cond = cond.float()
        d = self.net(cond) - self.net(torch.zeros_like(cond))
        nominal = cond.abs().amax(dim=-1, keepdim=True) == 0
        return torch.where(nominal, torch.zeros_like(d), d)


def _stem_forward(self, x):
    y = self._oe_orig_forward(x)
    cond = getattr(self, "_oe_cond", None)
    if cond is None:
        return y
    sc, sh = self.oe_stem_film(cond.to(y.device)).chunk(2, dim=-1)
    return y * (1.0 + sc[:, None, None, :].to(y.dtype)) + sh[:, None, None, :].to(y.dtype)


def stem_module(mdl):
    bb = mdl.backbone if hasattr(mdl, "backbone") else mdl.inner.backbone
    return bb.stages[0].downsample_cf2cl


def patch_stem_film(mdl):
    st = stem_module(mdl)
    st.oe_stem_film = CenteredFiLM(2, 2 * st.conv.out_channels).to(st.conv.weight.device)
    st._oe_cond = None
    st._oe_orig_forward = st.forward
    st.forward = types.MethodType(_stem_forward, st)


def set_stem_cond(mdl, cond):
    stem_module(mdl)._oe_cond = cond


def stem_cond(ws_rel, dts_rel):
    return torch.stack((torch.log(ws_rel.float().clamp_min(1e-3)), torch.log(dts_rel.float().clamp_min(1e-3))), dim=-1)


def lstm_cond(ws_rel, dts_rel):
    return torch.stack((torch.log(ws_rel.clamp_min(1e-3)), torch.log(dts_rel.clamp_min(1e-3)), torch.zeros_like(ws_rel)), dim=-1)


def _lstm_forward(self, x, h_and_c_previous=None):
    if h_and_c_previous is None:
        h_and_c_previous = (torch.zeros_like(x), torch.zeros_like(x))
    h_tm1, c_tm1 = h_and_c_previous
    if self.conv_only_hidden:
        h_tm1 = self.conv3x3_dws(h_tm1)
    xh = torch.cat((x, h_tm1), dim=1)
    if not self.conv_only_hidden:
        xh = self.conv3x3_dws(xh)
    mix = self.conv1x1(xh)
    gates, cell_input = torch.tensor_split(mix, [self.dim * 3], dim=1)
    cond = getattr(self, "_oe_cond", None)
    if cond is not None and hasattr(self, "oe_film"):
        fs = self.oe_film(cond.to(device=gates.device, dtype=torch.float32)).to(gates.dtype)
        scale, shift = fs.chunk(2, dim=1)
        gates = gates * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
    f_pre, i_pre, o_pre = torch.tensor_split(gates, 3, dim=1)
    i_scale = 1.0
    if cond is not None and (self._oe_pow or self._oe_zoh):
        s = torch.exp(cond[:, 1].to(device=gates.device, dtype=torch.float32))[:, None, None, None]
        u = F.logsigmoid(f_pre.float())
        f_nat = torch.sigmoid(f_pre)
        f_pow = torch.exp(s * u).to(f_nat.dtype)
        is_nom = (s - 1.0).abs() < 1e-6
        forget_gate = torch.where(is_nom, f_nat, f_pow)
        if self._oe_zoh:
            denom = torch.expm1(u)
            ratio = torch.where(denom.abs() < 1e-6, s.expand_as(u), torch.expm1(s * u) / denom.clamp_max(-1e-12))
            if self._oe_zoh_cap:
                ratio = torch.clamp(ratio, max=1.0)
            i_scale = torch.where(is_nom, torch.ones_like(f_pre), ratio.to(f_pre.dtype))
    else:
        forget_gate = torch.sigmoid(f_pre)
    input_gate = torch.sigmoid(i_pre) * i_scale
    output_gate = torch.sigmoid(o_pre)
    cell_input = self.cell_update_dropout(torch.tanh(cell_input))
    c_t = forget_gate * c_tm1 + input_gate * cell_input
    h_t = output_gate * torch.tanh(c_t)
    return h_t, c_t


def patch_lstm(mdl, dt_gate):
    n = 0
    for m in mdl.modules():
        if type(m).__name__ != "DWSConvLSTM2d":
            continue
        m._oe_cond = None
        m._oe_pow = "pow" in dt_gate
        m._oe_zoh = "zoh" in dt_gate
        m._oe_zoh_cap = "zoh_cap" in dt_gate
        if "film" in dt_gate:
            m.oe_film = CenteredFiLM(3, 6 * m.dim).to(next(m.parameters()).device)
        m.forward = types.MethodType(_lstm_forward, m)
        n += 1
    if not n:
        raise ValueError("no DWSConvLSTM2d layer to patch")
    return n


def set_lstm_cond(mdl, cond):
    for m in mdl.modules():
        if type(m).__name__ == "DWSConvLSTM2d" and hasattr(m, "_oe_cond"):
            m._oe_cond = cond


def _complex64(t):
    if t.is_complex():
        return t.to(torch.complex64)
    return torch.view_as_complex(t.float().contiguous())


def _expm1c(z):
    small = z.abs() < 1e-4
    ser = z * (1.0 + z / 2.0 + z * z / 6.0)
    return torch.where(small, ser, torch.exp(z) - 1.0)


def affine_coeffs(a, b, s):
    a128, b128 = a.to(torch.complex128), b.to(torch.complex128)
    s128 = s.to(torch.float64).to(torch.complex128)
    alpha = torch.log(a128)
    a_s = torch.exp(s128 * alpha)
    ratio = _expm1c(s128 * alpha) / _expm1c(alpha)
    ratio = torch.where(alpha.abs() < 1e-6, s128 + 0 * alpha, ratio)
    b_s = b128 * ratio
    nom = (s.to(torch.float64) - 1.0).abs() < 1e-6
    a_s = torch.where(nom, a128 + 0 * s128, a_s)
    b_s = torch.where(nom, b128 + 0 * s128, b_s)
    a32 = a_s.to(torch.complex64)
    mag = a32.abs()
    lim = 1.0 - 2.0 ** -24
    a32 = torch.where(mag >= 1.0, a32 * (lim / mag.clamp_min(1e-30)), a32)
    return a32, b_s.to(torch.complex64)


def is_zoh(ssm):
    return getattr(ssm.discretize, "__name__", "discretize_bilinear") == "discretize_zoh"


def nominal_ab(ssm, lam):
    base_dt = torch.exp(ssm.log_step.float())
    if is_zoh(ssm):
        a = torch.exp(base_dt * lam)
        return a, (a - 1.0) / lam
    half = 0.5 * base_dt * lam
    bl = 1.0 / (1.0 - half)
    return bl * (1.0 + half), bl * base_dt


def lambda_complex(ssm):
    if hasattr(ssm, "oe_lam_logneg"):
        rho_max = float(getattr(ssm, "_oe_rho_max", 1.0))
        if 0.0 < rho_max < 1.0:
            base_dt = torch.exp(ssm.log_step.float()).clamp_min(1e-6)
            re = -((-math.log(rho_max)) / base_dt + torch.exp(ssm.oe_lam_logneg.float()))
        else:
            re = -torch.exp(ssm.oe_lam_logneg.float())
        return torch.complex(re, ssm.oe_lam_im.float())
    return _complex64(ssm.Lambda)


def _s5_forward(self, signal, prev_state, step_scale=1.0):
    BHW, L, C = signal.shape
    ssm = self.seq
    B_tilde, C_tilde = ssm.get_BC_tilde()
    B_c, C_c = _complex64(B_tilde), _complex64(C_tilde)
    D_v = ssm.D.float()
    lam = lambda_complex(ssm)
    ss = getattr(self, "_step_scales", None)
    if ss is None:
        ss = torch.ones((1, L), device=signal.device, dtype=torch.float32)
    ss = ss.to(device=signal.device, dtype=torch.float32)
    B_sz = ss.shape[0]
    HW_sz = BHW // B_sz
    P = lam.shape[0]
    sig = signal.float()
    uB = torch.matmul(sig.to(torch.complex64), B_c.T).view(B_sz, HW_sz, L, P)
    if prev_state is None:
        x_c = torch.zeros((B_sz, HW_sz, P), device=signal.device, dtype=torch.complex64)
    elif prev_state.is_complex() or prev_state.shape[-1] == P:
        x_c = prev_state.to(torch.complex64).reshape(B_sz, HW_sz, P)
    else:
        x_c = torch.complex(prev_state[:, :P].float(), prev_state[:, P:].float()).reshape(B_sz, HW_sz, P)
    a, b = nominal_ab(ssm, lam)
    lam_s, b_s = affine_coeffs(a.view(1, 1, P), b.view(1, 1, P), ss.unsqueeze(-1))
    xs = []
    for t in range(L):
        x_c = x_c * lam_s[:, t, :].unsqueeze(1) + uB[:, :, t, :] * b_s[:, t, :].unsqueeze(1)
        xs.append(x_c)
    y = torch.matmul(torch.stack(xs, dim=2).reshape(BHW, L, P), C_c.T).real + sig * D_v.view(1, 1, C)
    return y.to(signal.dtype), x_c.reshape(BHW, P).detach()


def patch_s5(mdl, lhp, eps, rho_max):
    n = 0
    for m in mdl.modules():
        if type(m).__name__ != "S5":
            continue
        ssm = m.seq
        ssm._oe_rho_max = float(rho_max)
        if lhp and hasattr(ssm, "Lambda"):
            lam = ssm.Lambda.detach().float()
            re, im = lam[:, 0], lam[:, 1]
            if 0.0 < rho_max < 1.0:
                floor_neg = (-math.log(rho_max)) / torch.exp(ssm.log_step.detach().float()).clamp_min(1e-6)
                excess = torch.clamp(-re - floor_neg, min=eps)
            else:
                excess = torch.clamp(-re, min=eps)
            ssm.oe_lam_logneg = nn.Parameter(torch.log(excess).clone())
            ssm.oe_lam_im = nn.Parameter(im.clone())
            del ssm._parameters["Lambda"]
        m._step_scales = None
        m.forward = types.MethodType(_s5_forward, m)
        n += 1
    if not n:
        raise ValueError("no S5 layer to patch")
    return n


def set_step_scales(mdl, ss):
    for m in mdl.modules():
        if type(m).__name__ == "S5":
            m._step_scales = ss
