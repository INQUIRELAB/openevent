import math

import numpy as np

__all__ = ["RollingHorizonS5", "apply_discrete_radial_cap", "cap_s5_radial_poles", "fp16_pole_check", "radial_cap_radius"]


def _is_torch(x):
    return type(x).__module__.split(".")[0] == "torch"


def radial_cap_radius(dt, tau):
    """The discrete radius ``exp(-dt / tau)`` of a decay time ``tau`` for a pole that advances one step of length ``dt``."""
    dt, tau = float(dt), float(tau)
    if not (dt > 0 and math.isfinite(dt)):
        raise ValueError(f"dt must be a positive finite number, not {dt}")
    if not tau > 0:
        raise ValueError(f"tau must be positive, not {tau}")
    return math.exp(-dt / tau)


def apply_discrete_radial_cap(a, dt, tau):
    """Scale every discrete pole ``a`` with ``|a| > exp(-dt / tau)`` onto that radius, keeping its phase.

    ``a`` is a complex NumPy array or torch tensor; the result has the same type, dtype and device. Poles already inside
    the radius are returned unchanged, and the input coupling ``b`` is not touched."""
    rho = radial_cap_radius(dt, tau)
    if _is_torch(a):
        import torch
        mag = a.abs()
        return a * torch.clamp(rho / mag.clamp(min=1e-30), max=1.0).to(mag.dtype)
    arr = np.asarray(a)
    mag = np.abs(arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.minimum(1.0, rho / np.maximum(mag, 1e-30))
    return (arr * scale.astype(mag.dtype)).astype(arr.dtype, copy=False)


def fp16_pole_check(a):
    """Cast the real and imaginary parts of ``a`` to float16 and report ``max_abs`` and ``n_ge_1``, the number of poles whose
    float16 magnitude reaches the unit circle."""
    if _is_torch(a):
        a = a.detach().cpu().numpy()
    arr = np.asarray(a)
    re = np.real(arr).astype(np.float16).astype(np.float64)
    im = np.imag(arr).astype(np.float16).astype(np.float64)
    mag = np.hypot(re, im)
    return {"n_poles": int(mag.size), "max_abs": float(mag.max()) if mag.size else 0.0, "n_ge_1": int((mag >= 1.0).sum())}


def _stepped_s5(module):
    backend = getattr(module, "_backend", module)
    model = getattr(backend, "model", module)
    mods = model.modules() if hasattr(model, "modules") else []
    return [m for m in mods if hasattr(m, "_lr") and hasattr(m, "_li") and hasattr(m, "_br") and hasattr(m, "_bi")]


def _cap_stepped_s5_for_dt(backend, dt_us):
    """Update discrete poles and step-wise nominal input gain of a capped S5 backend for an elapsed step ``dt_us``."""
    dt_us = int(dt_us)
    if getattr(backend, "_oe_last_dt_us", None) == dt_us:
        return
    tau_s = getattr(backend, "_oe_tau_s", None)
    if tau_s is None:
        return
    import torch
    dt_s = dt_us / 1_000_000.0
    card = getattr(backend, "card", None)
    nom_dt_s = (card.nominal_dt_us / 1_000_000.0) if card is not None else float(getattr(backend, "_oe_nom_dt_s", 0.05))
    scale = dt_s / nom_dt_s
    layers = _stepped_s5(backend)
    with torch.no_grad():
        for m in layers:
            ssm = getattr(m, "seq", None)
            if ssm is not None and hasattr(ssm, "Lambda") and hasattr(ssm, "log_step") and callable(getattr(ssm, "discretize", None)):
                b_tilde, _ = ssm.get_BC_tilde()
                lam, b_bar = ssm.discretize(ssm.Lambda, b_tilde, torch.exp(ssm.log_step) * scale)
                a = torch.view_as_complex(lam.detach().double().contiguous())
                b_c = torch.view_as_complex(b_bar.detach().contiguous())
                m._br.copy_(b_c.real.to(m._br.dtype))
                m._bi.copy_(b_c.imag.to(m._bi.dtype))
            else:
                nr = getattr(m, "_oe_nom_lr", m._lr)
                ni = getattr(m, "_oe_nom_li", m._li)
                a = torch.complex(nr.double(), ni.double())
                if hasattr(m, "_oe_nom_br") and hasattr(m, "_oe_nom_bi"):
                    m._br.copy_(m._oe_nom_br.to(m._br.dtype))
                    m._bi.copy_(m._oe_nom_bi.to(m._bi.dtype))
            capped = apply_discrete_radial_cap(a, dt_s, tau_s)
            m._lr.copy_(capped.real.to(m._lr.dtype))
            m._li.copy_(capped.imag.to(m._li.dtype))
            m._oe_radial_capped = True
    backend._oe_last_dt_us = dt_us


def cap_s5_radial_poles(module, tau_s, dt_s=0.05, *, allow_offgrid=False):
    """Apply the radial cap ``|a| <= exp(-dt_s / tau_s)`` in place to every stepped S5 layer of ``module``.

    ``module`` is a ``CausalModel`` from ``openevent.models.load`` or a torch module whose S5 layers carry the discrete
    pole buffers ``_lr``/``_li`` and coupling buffers ``_br``/``_bi``. At the nominal step ``dt_s``, only the poles change
    and periodic chunk resets of a ``CausalModel`` loaded with ``streaming='published'`` are switched off, so the capped
    model streams reset-free. Passing ``allow_offgrid=True`` also allows a fixed-clock S5 ``CausalModel`` to step at
    arbitrary positive ``dt_us`` (e.g. 10 ms, 150 ms or irregular sparse overload), recomputing each layer's discrete
    poles and nominal Tustin input coupling for the elapsed step before applying the radial pole cap. Returns a report
    with the number of layers and capped poles, the largest magnitude after the cap, the float16 check of the capped
    poles, ``chunk_reset_cleared`` and ``allow_offgrid``."""
    import torch
    layers = _stepped_s5(module)
    if not layers:
        raise ValueError("no stepped S5 layer found; load the model with openevent.models.load or pass a module whose S5 layers hold _lr/_li buffers")
    rho = radial_cap_radius(dt_s, tau_s)
    backend = getattr(module, "_backend", None)
    cleared = bool(getattr(backend, "chunk", None))
    if backend is not None and hasattr(backend, "chunk"):
        backend.chunk = None
    if backend is not None:
        backend._oe_tau_s = float(tau_s)
        backend._oe_nom_dt_s = float(dt_s)
        backend._oe_allow_offgrid = bool(allow_offgrid)
        backend._oe_last_dt_us = int(round(float(dt_s) * 1_000_000.0))
    n_poles = n_capped = 0
    worst = 0.0
    fp16 = {"n_poles": 0, "max_abs": 0.0, "n_ge_1": 0}
    with torch.no_grad():
        for m in layers:
            if not hasattr(m, "_oe_nom_lr"):
                m.register_buffer("_oe_nom_lr", m._lr.detach().clone(), persistent=False)
                m.register_buffer("_oe_nom_li", m._li.detach().clone(), persistent=False)
            if not hasattr(m, "_oe_nom_br"):
                m.register_buffer("_oe_nom_br", m._br.detach().clone(), persistent=False)
                m.register_buffer("_oe_nom_bi", m._bi.detach().clone(), persistent=False)
            a = torch.complex(m._lr.double(), m._li.double())
            capped = apply_discrete_radial_cap(a, dt_s, tau_s)
            n_poles += int(a.numel())
            n_capped += int((a.abs() > rho).sum())
            m._lr.copy_(capped.real.to(m._lr.dtype))
            m._li.copy_(capped.imag.to(m._li.dtype))
            m._oe_radial_capped = True
            live = torch.complex(m._lr.double(), m._li.double())
            worst = max(worst, float(live.abs().max()))
            f = fp16_pole_check(live)
            fp16 = {"n_poles": fp16["n_poles"] + f["n_poles"], "max_abs": max(fp16["max_abs"], f["max_abs"]), "n_ge_1": fp16["n_ge_1"] + f["n_ge_1"]}
    return {"n_layers": len(layers), "n_poles": n_poles, "n_capped": n_capped, "radius": rho, "tau_s": float(tau_s), "dt_s": float(dt_s),
            "max_abs_a": worst, "fp16": fp16, "chunk_reset_cleared": cleared, "allow_offgrid": bool(allow_offgrid)}


def _expm1c(z):
    x, y = np.real(z), np.imag(z)
    return (np.expm1(x) * np.cos(y) - 2.0 * np.sin(0.5 * y) ** 2) + 1j * (np.exp(x) * np.sin(y))


def _phi(z):
    z = np.asarray(z, np.complex128)
    out = np.ones_like(z)
    nz = z != 0
    out[nz] = _expm1c(z[nz]) / z[nz]
    return out


class RollingHorizonS5:
    """A diagonal S5 recurrence replaced by the integral of each mode over the last ``horizon`` of elapsed time.

    ``a`` and ``b`` are the nominal discrete poles and input couplings of one layer (complex, shape ``(P,)``) for a step of
    length ``dt``. Drives are held constant over each pushed cell ``[t_start, t_end)``; with ``alpha = log(a)``,
    ``Phi(z) = (e^z - 1) / z`` and ``q = b / Phi(alpha)``, a cell with ages ``[l, r]`` in units of ``dt`` gets the tap
    ``w = q * exp(alpha * l) * (r - l) * Phi(alpha * (r - l))``, so the state is ``sum_j w_j u_j`` on any clock, its gain
    is at most ``|q| * J_H(Re alpha)`` with ``H = horizon / dt`` for every pole, and on the nominal grid it equals the
    zero-initialised recurrence over the last ``H`` inputs. Times may be in any unit shared by ``horizon``, ``dt`` and the
    cell boundaries; integer microseconds keep cell ages exact. Taps are complex64 and drives are NumPy arrays or torch
    tensors of shape ``(..., P)``."""

    def __init__(self, a, b, horizon=0.5, dt=0.05):
        if _is_torch(a):
            a = a.detach().cpu().numpy()
        if _is_torch(b):
            b = b.detach().cpu().numpy()
        a = np.asarray(a, np.complex128).reshape(-1)
        b = np.asarray(b, np.complex128).reshape(-1)
        if a.shape != b.shape:
            raise ValueError(f"a and b need the same number of modes, not {a.shape[0]} and {b.shape[0]}")
        if not (np.isfinite(a).all() and np.isfinite(b).all()) or (a == 0).any():
            raise ValueError("poles must be finite and nonzero")
        if not (horizon > 0 and dt > 0):
            raise ValueError(f"horizon and dt must be positive, not {horizon} and {dt}")
        self.a, self.b = a, b
        self.alpha = np.log(a)
        self.q = b / _phi(self.alpha)
        self.horizon, self.dt = horizon, dt
        self.H = horizon / dt
        self._cells = []

    @property
    def n_modes(self):
        return int(self.a.shape[0])

    def gain_bound(self):
        g = self.alpha.real
        H = float(self.H)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            J = np.where(np.abs(g) < 1e-12, H, np.expm1(g * H) / np.where(g == 0, 1.0, g))
        return np.abs(self.q) * J

    def reset(self):
        self._cells = []

    def ages(self, spans, t_now):
        lo = t_now - self.horizon
        keep = [i for i, (t0, t1) in enumerate(spans) if t1 > lo]
        l = np.array([(t_now - spans[i][1]) / self.dt for i in keep], np.float64)
        r = np.array([(t_now - max(spans[i][0], lo)) / self.dt for i in keep], np.float64)
        if keep and ((r - l <= 0).any() or (l < 0).any()):
            raise ValueError("cells must have positive length and end no later than t_now")
        return keep, l, r

    def taps(self, spans, t_now):
        keep, l, r = self.ages(spans, t_now)
        if not keep:
            return keep, np.zeros((0, self.n_modes), np.complex64)
        d = (r - l)[:, None]
        al = self.alpha[None, :]
        w = self.q[None, :] * np.exp(l[:, None] * al) * d * _phi(al * d)
        return keep, w.astype(np.complex64)

    def push(self, t_start, t_end, drive):
        if self._cells and t_start < self._cells[-1][1]:
            raise ValueError(f"cell [{t_start}, {t_end}) starts before the previous cell ends at {self._cells[-1][1]}")
        if not t_end > t_start:
            raise ValueError(f"cell [{t_start}, {t_end}) has no length")
        self._cells.append((t_start, t_end, drive))
        lo = t_end - self.horizon
        while self._cells and self._cells[0][1] <= lo:
            self._cells.pop(0)
        return self.state(t_end)

    def state(self, t_now=None):
        if not self._cells:
            raise ValueError("no cell has been pushed since the last reset")
        if t_now is None:
            t_now = self._cells[-1][1]
        keep, w = self.taps([(c[0], c[1]) for c in self._cells], t_now)
        drives = [self._cells[i][2] for i in keep]
        if _is_torch(drives[0]) if drives else _is_torch(self._cells[-1][2]):
            import torch
            ref = self._cells[-1][2]
            if not drives:
                return torch.zeros(ref.shape, dtype=torch.complex64, device=ref.device)
            U = torch.stack([u.to(torch.complex64) for u in drives])
            W = torch.from_numpy(w).to(U.device).reshape((len(drives),) + (1,) * (U.dim() - 2) + (self.n_modes,))
            return (W * U).sum(0)
        if not drives:
            return np.zeros(np.shape(self._cells[-1][2]), np.complex64)
        U = np.stack([np.asarray(u, np.complex64) for u in drives])
        W = w.reshape((len(drives),) + (1,) * (U.ndim - 2) + (self.n_modes,))
        return (W * U).sum(0)
