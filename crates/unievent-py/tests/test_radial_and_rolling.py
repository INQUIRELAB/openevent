import math

import numpy as np
import pytest

from openevent.models import RollingHorizonS5, apply_discrete_radial_cap, cap_s5_radial_poles, fp16_pole_check, radial_cap_radius

NOM = 50_000
GL_X, GL_W = np.polynomial.legendre.leggauss(64)


def disk(rng, shape, radius=1.0):
    return radius * np.sqrt(rng.uniform(0, 1, shape)) * np.exp(2j * np.pi * rng.uniform(0, 1, shape))


def spectrum(rng, n=48):
    inside = disk(rng, n)
    unstable = 1.02 * np.exp(2j * np.pi * rng.uniform(0, 1, 8))
    edge = np.array([1.0, 1.0 + 0j, -1.0, 0.999999, 1.0 + 1e-9, np.exp(1e-7j), 1.02, 1.02 * np.exp(0.3j), 0.5, 1e-3])
    return np.concatenate([inside, unstable, edge]).astype(np.complex128)


def couplings(rng, n):
    return (rng.normal(size=n) + 1j * rng.normal(size=n)) * 0.3


def test_radius_is_the_decay_time_formula():
    assert radial_cap_radius(0.05, 0.5) == pytest.approx(math.exp(-0.1), abs=0)
    with pytest.raises(ValueError):
        radial_cap_radius(0.05, 0.0)
    with pytest.raises(ValueError):
        radial_cap_radius(-1.0, 0.5)


@pytest.mark.parametrize("tau", [0.1, 0.25, 0.5, 1.0, 4.0, 30.0])
def test_cap_bounds_every_pole_and_keeps_phase(tau):
    rng = np.random.default_rng(0)
    a = spectrum(rng)
    rho = math.exp(-0.05 / tau)
    capped = apply_discrete_radial_cap(a, 0.05, tau)
    assert capped.dtype == a.dtype and capped.shape == a.shape
    assert np.abs(capped).max() <= rho * (1 + 1e-15)
    inside = np.abs(a) <= rho
    np.testing.assert_array_equal(capped[inside], a[inside])
    moved = ~inside
    np.testing.assert_allclose(np.abs(capped[moved]), rho, rtol=1e-15)
    np.testing.assert_allclose(np.angle(capped[moved]), np.angle(a[moved]), atol=1e-12)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("tau", [0.25, 0.5, 2.0, 30.0])
def test_capped_poles_stay_inside_the_unit_circle_in_float16(dtype, tau):
    rng = np.random.default_rng(1)
    for scale in (1.0, 1.02, 1.5, 10.0):
        a = (spectrum(rng) * scale).astype(dtype)
        before = fp16_pole_check(a)
        capped = apply_discrete_radial_cap(a, 0.05, tau)
        after = fp16_pole_check(capped)
        assert after["n_poles"] == a.size
        assert after["n_ge_1"] == 0 and after["max_abs"] < 1.0
        if scale > 1.0:
            assert before["n_ge_1"] > 0


def test_cap_leaves_the_input_coupling_alone_on_a_stepped_layer():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    a = spectrum(rng)
    b = couplings(rng, a.size)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for k, v in (("lr", a.real), ("li", a.imag), ("br", b.real), ("bi", b.imag)):
                self.register_buffer("_" + k, torch.tensor(v, dtype=torch.float32))

    net = torch.nn.Sequential(Layer(), torch.nn.Linear(2, 2), Layer())
    br = [m._br.clone() for m in net if hasattr(m, "_br")]
    bi = [m._bi.clone() for m in net if hasattr(m, "_bi")]
    rep = cap_s5_radial_poles(net, tau_s=0.5, dt_s=0.05)
    rho = math.exp(-0.1)
    assert rep["n_layers"] == 2 and rep["n_poles"] == 2 * a.size
    assert rep["n_capped"] == 2 * int((np.abs(a.astype(np.complex64)) > rho).sum())
    assert rep["max_abs_a"] <= rho * (1 + 1e-6) and rep["fp16"]["n_ge_1"] == 0
    for m, r0, i0 in zip([m for m in net if hasattr(m, "_br")], br, bi):
        assert torch.equal(m._br, r0) and torch.equal(m._bi, i0)
    t = apply_discrete_radial_cap(torch.tensor(a, dtype=torch.complex64), 0.05, 0.5)
    assert t.dtype == torch.complex64 and float(t.abs().max()) <= rho * (1 + 1e-6)
    with pytest.raises(ValueError, match="no stepped S5 layer"):
        cap_s5_radial_poles(torch.nn.Linear(2, 2), 0.5)


def test_anytime_s5_card_streams_reset_free():
    from openevent.models import load
    card = load("openevent-anytime-s5-s-gen1", pretrained=False)
    assert card.chunk is None and card.state_policy == "reset_on_reset"


def test_cap_clears_periodic_chunk_resets_on_a_loaded_model():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    a = spectrum(rng)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for k, v in (("lr", a.real), ("li", a.imag), ("br", a.real), ("bi", a.imag)):
                self.register_buffer("_" + k, torch.tensor(v, dtype=torch.float32))

    class Backend:
        def __init__(self):
            self.model = torch.nn.Sequential(Layer())
            self.chunk = 21

    class Loaded:
        def __init__(self):
            self._backend = Backend()

    m = Loaded()
    rep = cap_s5_radial_poles(m, tau_s=0.5)
    assert m._backend.chunk is None and rep["chunk_reset_cleared"] is True
    assert cap_s5_radial_poles(m, tau_s=0.5)["chunk_reset_cleared"] is False


def quadrature_state(alpha, q, spans, U, t_now, horizon):
    lo = t_now - horizon
    x = np.zeros(alpha.shape, np.complex128)
    for (s0, s1), u in zip(spans, U):
        if s1 <= lo:
            continue
        a0 = max(s0, lo)
        t = 0.5 * (s1 - a0) * GL_X + 0.5 * (s1 + a0)
        w = 0.5 * (s1 - a0) * GL_W / NOM
        age = (t_now - t) / NOM
        x += q * (w[:, None] * np.exp(age[:, None] * alpha[None, :])).sum(0) * u
    return x


def irregular_spans(rng, n=60):
    t, spans = 0, []
    for i in range(n):
        g = int(rng.choice([10_000, 50_000, 150_000])) if i % 3 else int(np.clip(4 * 12_500 + rng.uniform(-20_000, 20_000), 1, None))
        spans.append((t, t + g))
        t += g
    return spans


@pytest.mark.parametrize("horizon", [500_000, 275_000, 350_000])
def test_rolling_taps_match_fp64_quadrature(horizon):
    rng = np.random.default_rng(7)
    a = spectrum(rng)
    b = couplings(rng, a.size)
    r = RollingHorizonS5(a, b, horizon=horizon, dt=NOM)
    spans = irregular_spans(rng)
    U = [disk(rng, a.size).astype(np.complex64) for _ in spans]
    worst_tap = worst_state = 0.0
    for k in range(5, len(spans)):
        t_now = spans[k][1]
        keep, w = r.taps(spans[: k + 1], t_now)
        assert w.dtype == np.complex64
        for j, i in enumerate(keep):
            ref = quadrature_state(r.alpha, r.q, [spans[i]], [np.ones(a.size)], t_now, horizon)
            worst_tap = max(worst_tap, float(np.abs(w[j].astype(np.complex128) - ref).max()))
        r.reset()
        for i in range(k + 1):
            x = r.push(spans[i][0], spans[i][1], U[i])
        ref = quadrature_state(r.alpha, r.q, spans[: k + 1], [u.astype(np.complex128) for u in U[: k + 1]], t_now, horizon)
        worst_state = max(worst_state, float(np.abs(x.astype(np.complex128) - ref).max() / max(1.0, np.abs(ref).max())))
    assert worst_tap < 1e-6
    assert worst_state < 1e-6


def test_rolling_equals_the_zero_initialised_recurrence_on_the_nominal_grid():
    rng = np.random.default_rng(3)
    a = spectrum(rng)
    b = couplings(rng, a.size)
    H = 10
    r = RollingHorizonS5(a, b, horizon=H * NOM, dt=NOM)
    U = [disk(rng, a.size).astype(np.complex64) for _ in range(40)]
    for k in range(len(U)):
        x = r.push(k * NOM, (k + 1) * NOM, U[k]).astype(np.complex128)
        ref = np.zeros(a.size, np.complex128)
        for u in U[max(0, k + 1 - H): k + 1]:
            ref = a * ref + b * u.astype(np.complex128)
        assert np.abs(x - ref).max() / max(1.0, np.abs(ref).max()) < 1e-6, k


def test_rolling_state_stays_bounded_for_growing_poles():
    rng = np.random.default_rng(4)
    a = 1.02 * np.exp(2j * np.pi * rng.uniform(0, 1, 32))
    a[:4] = [1.02, 1.02 * np.exp(0.01j), 1.02 * np.exp(-0.5j), -1.02]
    b = couplings(rng, a.size)
    r = RollingHorizonS5(a, b, horizon=500_000, dt=NOM)
    bound = r.gain_bound()
    worst = 0.0
    x_free = np.zeros(a.size, np.complex128)
    for k in range(1200):
        u = disk(rng, a.size).astype(np.complex64)
        x = r.push(k * NOM, (k + 1) * NOM, u)
        x_free = a * x_free + b * u
        assert np.isfinite(x).all()
        worst = max(worst, float((np.abs(x) / bound).max()))
    assert worst <= 1 + 1e-5
    assert np.abs(x_free).max() > 1e6 * bound.max()


def test_rolling_accepts_torch_drives_with_leading_dimensions():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    a, b = spectrum(rng), None
    b = couplings(rng, a.size)
    rn, rt = RollingHorizonS5(a, b), RollingHorizonS5(torch.tensor(a), torch.tensor(b))
    t = 0.0
    for k in range(25):
        dt = float(rng.choice([0.01, 0.05, 0.15]))
        u = disk(rng, (3, a.size)).astype(np.complex64)
        xn = rn.push(t, t + dt, u)
        xt = rt.push(t, t + dt, torch.from_numpy(u))
        t += dt
        assert xt.dtype == torch.complex64 and tuple(xt.shape) == (3, a.size)
        np.testing.assert_allclose(xt.numpy(), xn, rtol=1e-6, atol=1e-6)


def test_rolling_rejects_bad_cells():
    r = RollingHorizonS5([0.5 + 0j], [1.0 + 0j], horizon=10, dt=1)
    r.push(0, 1, np.ones(1, np.complex64))
    with pytest.raises(ValueError):
        r.push(0, 2, np.ones(1, np.complex64))
    with pytest.raises(ValueError):
        r.push(3, 3, np.ones(1, np.complex64))
    with pytest.raises(ValueError):
        RollingHorizonS5([0j], [1 + 0j])


def test_spectral_reports_executed_capped_poles_after_radial_cap():
    torch = pytest.importorskip("torch")
    from openevent.models._adapters import spectral

    class MockSSM(torch.nn.Module):
        def __init__(self, lam_c, dt_val=0.05):
            super().__init__()
            self.Lambda = torch.nn.Parameter(torch.stack([lam_c.real, lam_c.imag], dim=-1).float())
            self.log_step = torch.nn.Parameter(torch.full((lam_c.numel(),), math.log(dt_val), dtype=torch.float32))
            self.discretize = None

    class S5(torch.nn.Module):
        def __init__(self, lam_c, dt_val=0.05):
            super().__init__()
            self.seq = MockSSM(lam_c, dt_val)
            z = lam_c * dt_val
            a = (1.0 + 0.5 * z) / (1.0 - 0.5 * z)
            b = torch.ones_like(a)
            for k, v in (("lr", a.real), ("li", a.imag), ("br", b.real), ("bi", b.imag)):
                self.register_buffer("_" + k, v.float())

    lam = torch.complex(
        torch.tensor([0.5, 0.2, -0.05, -2.0], dtype=torch.float64),
        torch.tensor([0.1, -0.3, 0.4, 0.0], dtype=torch.float64),
    )
    net = torch.nn.Sequential(S5(lam))

    before = spectral(net, streaming="published")
    assert before.n_modes == 4
    assert before.n_rhp == 2
    assert before.rho_discrete_nominal > 1.0
    assert before.discretizer == "bilinear"

    rep = cap_s5_radial_poles(net, tau_s=0.5, dt_s=0.05)
    rho = math.exp(-0.1)
    assert rep["n_layers"] == 1 and rep["max_abs_a"] <= rho * (1 + 1e-6)

    after = spectral(net, streaming="reset_free")
    assert after.n_modes == 4
    assert after.n_rhp == 0
    assert after.rho_discrete_nominal <= rho * (1 + 1e-6)
    assert after.rho_zoh <= rho * (1 + 1e-6)
    assert after.discretizer == "radial_cap"


def test_fixed_s5_cards_reject_offgrid_by_default_and_accept_after_allow_offgrid():
    torch = pytest.importorskip("torch")
    from openevent.models import info
    from openevent.models._adapters import CausalModel
    from openevent.models._radial_and_rolling import _cap_stepped_s5_for_dt

    class MockTustinSSM(torch.nn.Module):
        def __init__(self, lam_c, dt_val=0.05):
            super().__init__()
            self.Lambda = torch.nn.Parameter(torch.stack([lam_c.real, lam_c.imag], dim=-1).float())
            self.log_step = torch.nn.Parameter(torch.full((lam_c.numel(),), math.log(dt_val), dtype=torch.float32))

        def get_BC_tilde(self):
            return torch.ones_like(self.Lambda), torch.ones_like(self.Lambda)

        def discretize(self, Lambda, B_tilde, step):
            lam = torch.view_as_complex(Lambda.double())
            b_t = torch.view_as_complex(B_tilde.double())
            s = step.double()
            z = lam * s
            inv = 1.0 / (1.0 - 0.5 * z)
            a = inv * (1.0 + 0.5 * z)
            b_bar = (inv * s) * b_t
            return torch.view_as_real(a).float(), torch.view_as_real(b_bar).float()

    class S5Layer(torch.nn.Module):
        def __init__(self, lam_c, dt_val=0.05):
            super().__init__()
            self.seq = MockTustinSSM(lam_c, dt_val)
            a, b = self.seq.discretize(self.seq.Lambda, *self.seq.get_BC_tilde()[:1], torch.exp(self.seq.log_step))
            a_c = torch.view_as_complex(a)
            b_c = torch.view_as_complex(b)
            for k, v in (("lr", a_c.real), ("li", a_c.imag), ("br", b_c.real), ("bi", b_c.imag)):
                self.register_buffer("_" + k, v.detach().float().clone())

    class DummyBackend:
        def __init__(self, card, net):
            self.card = card
            self.model = net
            self.chunk = card.chunk

        def reset(self):
            pass

    lam = torch.complex(
        torch.tensor([0.5, -0.05, -0.4, -3.0], dtype=torch.float64),
        torch.tensor([0.1, 0.2, -0.3, 0.0], dtype=torch.float64),
    )
    for card_name in ("s5vit-s-gen1", "s5vit-b-gen1", "s5vit-s-1mpx", "s5vit-b-1mpx"):
        card = info(card_name)
        layer = S5Layer(lam)
        br0, bi0 = layer._br.clone(), layer._bi.clone()
        backend = DummyBackend(card, torch.nn.Sequential(layer))
        cm = CausalModel.__new__(CausalModel)
        cm.card = card
        cm._backend = backend
        cm._end = 0

        # Unmodified fixed-clock S5 card rejects off-grid dt_us
        assert cm._clock(50_000, None, None) == (50_000, 50_000, 50_000)
        for bad_dt in (10_000, 150_000, 200_000):
            with pytest.raises(ValueError, match="fixed 50000 us clock"):
                cm._clock(bad_dt, None, None)

        # Enabling off-grid via cap_s5_radial_poles unlocks 10 ms, 150 ms, and 200 ms (4x sparse)
        tau_s = 0.5 if card.dataset == "gen1" else 0.25
        rep = cap_s5_radial_poles(cm, tau_s=tau_s, dt_s=0.05, allow_offgrid=True)
        assert rep["allow_offgrid"] is True and rep["chunk_reset_cleared"] is True
        assert cm._clock(10_000, None, None) == (10_000, 10_000, 10_000)
        assert cm._clock(150_000, None, None) == (150_000, 150_000, 50_000)
        assert cm._clock(200_000, None, 50_000) == (200_000, 200_000, 50_000)
        with pytest.raises(ValueError, match="exceeds dt_us"):
            cm._clock(10_000, None, 50_000)

        # Per-step rescaling keeps every pole within exp(-dt / tau_s) and updates b to the step-wise nominal Tustin gain
        b_tilde_c = torch.view_as_complex(layer.seq.get_BC_tilde()[0].double())
        nom_step = torch.exp(layer.seq.log_step.double())
        for dt_us in (10_000, 150_000, 200_000, 50_000):
            _cap_stepped_s5_for_dt(backend, dt_us)
            live = torch.complex(layer._lr.double(), layer._li.double())
            live_b = torch.complex(layer._br.double(), layer._bi.double())
            dt_s = dt_us / 1_000_000.0
            rho = math.exp(-dt_s / tau_s)
            assert float(live.abs().max()) <= rho * (1 + 1e-6)
            assert fp16_pole_check(live)["n_ge_1"] == 0
            s_k = nom_step * (dt_s / 0.05)
            z_k = lam * s_k
            exp_a = apply_discrete_radial_cap((1.0 + 0.5 * z_k) / (1.0 - 0.5 * z_k), dt_s, tau_s)
            exp_b = (s_k / (1.0 - 0.5 * z_k)) * b_tilde_c
            torch.testing.assert_close(live, exp_a, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(live_b, exp_b, rtol=1e-5, atol=1e-6)
            if dt_us == 50_000:
                torch.testing.assert_close(layer._br, br0, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(layer._bi, bi0, rtol=1e-6, atol=1e-6)
            else:
                assert not torch.allclose(layer._br, br0)
