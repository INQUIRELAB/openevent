import os, sys, tempfile
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cupy")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)
from event_vision_sdk import gpu_store as oe

dev = torch.device("cuda")

def rvt2024(x, y, p, t, H, W, ds=1, L=50000):
    dev = t.device
    t = t.to(torch.int64)
    HO, WO = -(-H // ds), -(-W // ds)
    PLANE = HO * WO
    CELL = 20 * PLANE
    nw = -(-(int(t[-1]) + 1) // L)
    xs, ys = x.to(torch.int64) // ds, y.to(torch.int64) // ds
    pix = (p > 0).to(torch.int64) * (10 * PLANE) + ys * WO + xs
    w = torch.div(t + 1, L, rounding_mode="floor")
    sec = ((t + 1) % L == 0) & (w >= 1)
    pm = w < nw
    ww = torch.cat([w[pm], w[sec] - 1])
    tt = torch.cat([t[pm], t[sec]])
    pp = torch.cat([pix[pm], pix[sec]])
    big = torch.iinfo(torch.int64).max
    lo = torch.full((nw,), big, dtype=torch.int64, device=dev).scatter_reduce(0, ww, tt, "amin")
    hi = torch.full((nw,), -1, dtype=torch.int64, device=dev).scatter_reduce(0, ww, tt, "amax")
    span = (hi - lo).clamp(min=1)
    b = torch.div((tt - lo[ww]) * 10, span[ww], rounding_mode="floor").clamp(max=9)
    idx = ww * CELL + b * PLANE + pp
    acc = torch.zeros(nw * CELL, dtype=torch.int32, device=dev)
    acc.index_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
    return acc.bitwise_and(255).clamp(max=10).to(torch.uint8).view(nw, 20, HO, WO)



def synth(H, W, n, T, seed):
    g = np.random.default_rng(seed)
    t = np.sort(g.integers(0, T, n))
    t[: n // 50] = (g.integers(1, T // 50000, n // 50) * 50000 - 1)
    t = np.sort(t)
    x = g.integers(0, W, n)
    y = g.integers(0, H, n)
    p = g.integers(0, 2, n)
    hot = (t > 120000) & (t < 121500)
    x[hot], y[hot] = 7, 5
    return x.astype(np.uint16), y.astype(np.uint16), p.astype(np.uint8), t


def roundtrip(H, W, n, T, seed, chunk):
    x, y, p, t = synth(H, W, n, T, seed)
    meta, arrs = oe.encode(x, y, p, t, W, H, dev, chunk=chunk)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.oeb")
        oe.write(f, meta, arrs)
        m2 = oe.read_header(f)
        buf = torch.from_numpy(np.fromfile(f, dtype=np.uint8)).to(dev)
    return (x, y, p, t), m2, buf


def key(x, y, p, t, W):
    return torch.sort(((torch.as_tensor(t).to(dev).long() * 2 + torch.as_tensor(p).to(dev).long()) << 21) | (torch.as_tensor(y).to(dev).long() * W + torch.as_tensor(x).to(dev).long())).values


def test_encode_decode_lossless():
    for chunk in (10_000_000, 7_000):
        (x, y, p, t), m, buf = roundtrip(240, 304, 40_000, 400_000, 1, chunk)
        assert m["n"] == 40_000 and m["tlast"] == int(t[-1])
        dx, dy, dp, dt = oe.decode(buf, m)
        assert torch.equal(key(x, y, p, t, 304), key(dx, dy, dp, dt, 304))


def test_fill_matches_reference():
    for H, W, ds, chunk in ((240, 304, 1, 10_000_000), (72, 128, 2, 9_000)):
        (x, y, p, t), m, buf = roundtrip(H, W, 60_000, 420_000, 2, chunk)
        ref = rvt2024(*(torch.as_tensor(np.asarray(a).astype(np.int64)).to(dev) for a in (x, y, p, t)), H, W, ds)
        f = oe.Filler(H, W, ds, R=7)
        pl = f.plan(buf, m)
        assert pl["nw"] == ref.shape[0]
        out = torch.empty(pl["nw"] * f.cell, dtype=torch.uint8, device=dev)
        got = f.fill(pl, 0, pl["nw"], out)
        assert torch.equal(got, ref)
        assert int(ref[:, :, 5 // ds, 7 // ds].max()) <= 10


def test_store_stream_matches_reference():
    with tempfile.TemporaryDirectory() as d:
        paths, refs = [], []
        for s in range(3):
            x, y, p, t = synth(240, 304, 30_000, 300_000, 10 + s)
            meta, arrs = oe.encode(x, y, p, t, 304, 240, dev)
            f = os.path.join(d, f"{s}.oeb")
            oe.write(f, meta, arrs)
            paths.append(f)
            refs.append(rvt2024(*(torch.as_tensor(np.asarray(a).astype(np.int64)).to(dev) for a in (x, y, p, t)), 240, 304))
        for piece in (1 << 20, 4096):
            st = oe.StoreStream(paths, 240, 304, batch=4, readers=3, piece=piece)
            got = {}
            for i, j0, o in st:
                got.setdefault(i, []).append(o.clone())
            for i in range(3):
                assert torch.equal(torch.cat(got[i]), refs[i])
            assert st.windows == sum(r.shape[0] for r in refs)
