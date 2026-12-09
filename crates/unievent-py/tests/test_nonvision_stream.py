import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openevent.bench import NONVISION_RECIPE, nonvision_eval_streams, nonvision_stream, nonvision_training_batch, preregistered_fill

CPU_U_HEAD = [-0.00384, -0.32724, 0.42638, 0.35168, 1.62814, 0.822, 0.52145, -0.75855]


def numpy_targets(u):
    u = np.asarray(u, np.float64)
    k = NONVISION_RECIPE["kernel_len"]
    lags = np.arange(k, dtype=np.float64)
    T = u.shape[1]

    def filt(tau, freq):
        w = np.exp(-lags / tau) * np.cos(freq * lags)
        w = w / np.abs(w).sum()
        out = np.zeros_like(u)
        for lag in range(k):
            out[:, lag:] += w[lag] * u[:, : T - lag]
        return out

    ff, fm, fs = (filt(*NONVISION_RECIPE["filters"][n]) for n in ("fast", "medium", "slow"))
    return np.stack([np.tanh(ff[..., 0] - ff[..., 1]) + 0.5 * fm[..., 2],
                     np.tanh(fm[..., 3] - 0.5 * fm[..., 4]) + 0.5 * fs[..., 5],
                     np.sin(ff[..., 6] + fm[..., 7]) + 0.4 * fs[..., 0],
                     0.5 * np.tanh(fs[..., 1] - fs[..., 2]) + 0.5 * ff[..., 3]], -1)


def test_shapes_and_dtypes():
    u, y = nonvision_stream(3, 777, seed=5)
    assert tuple(u.shape) == (3, 777, 8) and tuple(y.shape) == (3, 777, 4)
    assert u.dtype == torch.float32 and y.dtype == torch.float32


def test_same_seed_same_bytes_and_new_seed_new_stream():
    u1, y1 = nonvision_stream(4, 600, seed=42)
    u2, y2 = nonvision_stream(4, 600, seed=42)
    assert u1.numpy().tobytes() == u2.numpy().tobytes() and y1.numpy().tobytes() == y2.numpy().tobytes()
    u3, _ = nonvision_stream(4, 600, seed=43)
    assert not torch.equal(u1, u3)


def test_cpu_stream_is_pinned():
    u, _ = nonvision_stream(2, 16, seed=0)
    np.testing.assert_allclose(u[0, 0].numpy(), CPU_U_HEAD, atol=1e-4)


def test_targets_follow_the_written_filters():
    u, y = nonvision_stream(2, 700, seed=11)
    np.testing.assert_allclose(y.numpy(), numpy_targets(u.numpy()), atol=2e-5)


def test_regimes_switch_every_250_steps():
    u_a, _ = nonvision_stream(1, 1000, seed=3)
    g = torch.Generator().manual_seed(3)
    noise = torch.randn((1, 1000, 8), generator=g) * 0.7 + 0.5
    offsets = (u_a - noise)[0]
    for s0 in (0, 250, 500, 750):
        block = offsets[s0: s0 + 250]
        assert torch.allclose(block, block[:1].expand_as(block), atol=1e-6)
    assert not torch.allclose(offsets[249], offsets[250])


def test_training_and_eval_batches_follow_the_recipe():
    t = NONVISION_RECIPE["train"]
    u, y = nonvision_training_batch(32, step=7, seed=41)
    full_u, full_y = nonvision_stream(t["batch"], 32 + t["burn_in"], seed=41 * t["seed_stride"] + 7)
    assert torch.equal(u, full_u[:, t["burn_in"]:]) and torch.equal(y, full_y[:, t["burn_in"]:])
    assert tuple(u.shape) == (24, 32, 8)
    u_e, y_e = nonvision_eval_streams()
    assert tuple(u_e.shape) == (16, 4000, 8) and tuple(y_e.shape) == (16, 4000, 4)
    assert t["lr"] == 2e-3 and t["lr_ssm"] == 1e-4 and t["steps"] == 700 and t["batch"] == 24


def test_preregistered_fill():
    f = preregistered_fill(32)
    assert f["rho_dc"] == pytest.approx(31 / 33) and f["rho_var"] == pytest.approx(math.sqrt(31 / 33))
    assert f["tau_dc"] == pytest.approx(15.99, abs=0.01) and f["tau_var"] == pytest.approx(2 * f["tau_dc"], rel=1e-3)
    with pytest.raises(ValueError):
        preregistered_fill(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_stream_is_deterministic():
    u1, y1 = nonvision_stream(2, 300, seed=999999, device="cuda")
    u2, y2 = nonvision_stream(2, 300, seed=999999, device="cuda")
    assert torch.equal(u1, u2) and torch.equal(y1, y2)
