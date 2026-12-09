import importlib.util

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import _native as n
from conftest import synth_events

HAS_CUPY = importlib.util.find_spec("cupy") is not None


def _gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.mark.parametrize("name,needle", [("evt3_decode", "evt3_walk"), ("recon", "k_vox"), ("baf", "b_baf"), ("opc_base", "struct Ctx"), ("opc_cpu", "")])
def test_kernel_source(name, needle):
    s = n.kernel_source(name)
    assert len(s) > 100 and needle in s


def test_kernel_source_unknown():
    with pytest.raises(ValueError):
        n.kernel_source("nope")


@pytest.fixture(scope="module")
def evt3(tmp_path_factory):
    ev = synth_events(40000, w=320, h=240, span=400_000, seed=5)
    p = tmp_path_factory.mktemp("journal") / "s.raw"
    ue.write_raw(str(p), ev, format="evt3")
    return str(p)


def test_rvt_cpu_counts_match_numpy(evt3):
    out = ue.tensor_cpu.rvt_cpu(evt3, 240, 320, bins=1, cutoff=255, window_us=50_000, threads=2)
    r = ue.read(evt3)
    t = r.records["t"]
    assert out.dtype == np.uint8 and out.shape[1:] == (2, 240, 320) and out.shape[0] >= 7
    for k in range(out.shape[0]):
        s = r.records[(t >= k * 50_000) & (t < (k + 1) * 50_000)]
        ref = np.zeros((2, 240, 320), np.int64)
        np.add.at(ref, (s["p"].astype(np.int64), s["y"].astype(np.int64), s["x"].astype(np.int64)), 1)
        assert np.array_equal(out[k].astype(np.int64), np.minimum(ref, 255))


def test_rvt_cpu_threads_agree(evt3):
    a = ue.tensor_cpu.rvt_cpu(evt3, 240, 320, threads=1)
    b = ue.tensor_cpu.rvt_cpu(evt3, 240, 320, threads=4)
    assert a.shape[1] == 20 and np.array_equal(a, b)


def test_rvt_cpu_rejects_missing_file(tmp_path):
    with pytest.raises(RuntimeError):
        ue.tensor_cpu.rvt_cpu(str(tmp_path / "none.raw"), 240, 320)


def test_normal_flow_parallel_matches_serial():
    ev = synth_events(30000, w=128, h=96, span=300_000, seed=3)
    x, y, p, t = (ev.records[k] for k in ("x", "y", "p", "t"))
    f = ue.flow.NormalFlowCpu(128, 96, 32)
    a = f(x.astype(np.uint16), y.astype(np.uint16), p.astype(np.uint8), t.astype(np.uint64))
    b = f(x.astype(np.uint16), y.astype(np.uint16), p.astype(np.uint8), t.astype(np.uint64), threads=4, slab=4096)
    assert a[0].shape == (30000,) and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    vx, vy = ue.flow.normal_flow(x, y, p, t, 128, 96)
    ok = a[0] != np.iinfo(np.int32).min
    assert np.array_equal(np.isnan(vx), ~ok) and np.allclose(vx[ok], a[0][ok] * f.px_per_s)


def test_normal_flow_rejects_outside():
    f = ue.flow.NormalFlowCpu(8, 8)
    with pytest.raises(ValueError):
        f(np.array([9], np.uint16), np.array([0], np.uint16), np.array([1], np.uint8), np.array([5], np.uint64))


def test_motion_exports_cmax():
    assert ue.motion.CmaxGpu is n.CmaxGpu


def test_sim_rejects_unknown_parameter():
    with pytest.raises(ValueError):
        ue.sim.SimulatorGpu(16, 16, bogus=1)


@pytest.mark.skipif(not _gpu(), reason="needs an NVIDIA GPU")
def test_sim_gpu_emits_events_inside_geometry():
    from event_vision_sdk.gpu import _nvrtc_paths
    s = ue.sim.SimulatorGpu(32, 24, 0, _nvrtc_paths())
    fr = np.zeros((3, 24, 32), np.uint8)
    fr[1] = 200
    fr[2] = 20
    x, y, p, t = s.push(np.array([0, 10_000, 20_000], np.int64), fr)
    assert x.size > 0 and x.max() < 32 and y.max() < 24 and set(np.unique(p)) <= {0, 1, -1}


@pytest.mark.skipif(not HAS_CUPY, reason="needs cupy")
def test_cupy_modules_import():
    for m in ("baf", "recon", "opc", "opc_ops", "opc_cpu"):
        assert getattr(ue, m) is not None
    assert ue.baf.BafGpu and ue.recon.Recon and ue.opc.Plan
