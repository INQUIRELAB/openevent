import sys, os, json, time
import numpy as np
try:
    import cupy as cp
except ImportError:
    cp = None

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "..", "cuda", "oes_decode.cu")).read()
SMEM = 8 * 4096 + 4 * 4 * 4096 + 8 * 32 + 4 * 32
EV = np.dtype({"names": ["x", "y", "p", "t"], "formats": ["<u2", "<u2", "<i2", "<i8"], "offsets": [0, 2, 4, 8], "itemsize": 16})


def kernel():
    k = cp.RawKernel(SRC, "oes_decode", options=("-std=c++14",))
    k.max_dynamic_shared_size_bytes = SMEM
    return k


def parse(b):
    h = np.frombuffer(b[:64].tobytes(), dtype=np.uint64)
    n, nb, dir_off = int(h[3]), int(h[4]), int(h[5])
    w, hh = int(np.frombuffer(b[16:24].tobytes(), dtype=np.uint32)[0]), int(np.frombuffer(b[16:24].tobytes(), dtype=np.uint32)[1])
    d = np.frombuffer(b[dir_off:dir_off + 32 * nb].tobytes(), dtype=np.uint64).reshape(nb, 4)
    return n, nb, w, hh, np.ascontiguousarray(d[:, 0]), np.ascontiguousarray(d[:, 1])


def ref_hist(a, W, H):
    m = (a["x"] < W) & (a["y"] < H)
    c = (a["p"] > 0).astype(np.int64)
    return np.bincount((c[m] * H + a["y"][m].astype(np.int64)) * W + a["x"][m], minlength=2 * H * W).astype(np.int32)


def digest(a, hist):
    import hashlib
    f = {k: hashlib.sha256(np.ascontiguousarray(a[k]).tobytes()).hexdigest() for k in ("x", "y", "p", "t")}
    return dict(n=int(len(a)), fields=f, hist=hashlib.sha256(np.ascontiguousarray(hist).tobytes()).hexdigest())


def timed(f, reps):
    s, e = cp.cuda.Event(), cp.cuda.Event()
    f()
    cp.cuda.Device().synchronize()
    ts = []
    for _ in range(reps):
        s.record()
        f()
        e.record()
        e.synchronize()
        ts.append(cp.cuda.get_elapsed_time(s, e) / 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def run(oes, ref, count, reps=20):
    k = kernel()
    b = np.fromfile(oes, dtype=np.uint8)
    n, nb, W, H, offs, firsts = parse(b)
    pinned = cp.cuda.alloc_pinned_memory(b.nbytes)
    hb = np.frombuffer(pinned, dtype=np.uint8, count=b.nbytes)
    hb[:] = b
    d_offs, d_first = cp.asarray(offs), cp.asarray(firsts)
    d_b = cp.empty(b.nbytes, dtype=cp.uint8)
    h2d = timed(lambda: d_b.set(hb), 5)
    out = cp.empty((n, 2), dtype=cp.uint64)
    hist = cp.zeros(2 * H * W, dtype=cp.int32)
    grid, blk = (nb,), (256,)
    dec = lambda: k(grid, blk, (d_b, d_offs, d_first, np.int32(nb), out, hist, np.int32(W), np.int32(H), np.int32(0)), shared_mem=SMEM)
    t_dec = timed(dec, reps)
    def hst():
        hist.fill(0)
        k(grid, blk, (d_b, d_offs, d_first, np.int32(nb), out, hist, np.int32(W), np.int32(H), np.int32(1)), shared_mem=SMEM)
    t_hist = timed(hst, reps)
    def e2e():
        d_b.set(hb)
        hst()
    t_e2e = timed(e2e, 5)
    dec()
    got = out.get().view(EV).reshape(-1)
    hst()
    hg = hist.get().astype(np.int32)
    if ref.endswith(".json"):
        want = json.load(open(ref))
        mine = digest(got, hg)
        eq = bool(want["n"] == n and want["fields"] == mine["fields"])
        heq = bool(want["hist"] == mine["hist"])
    else:
        a = np.fromfile(ref, dtype=EV, count=count if count else -1)[:n]
        eq = bool(len(a) == n and all(np.array_equal(got[f], a[f]) for f in ("x", "y", "p", "t")))
        heq = bool(np.array_equal(hg, ref_hist(a, W, H)))
    dev = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    return dict(oes=oes, device=dev, events=n, blocks=nb, file_bytes=int(b.nbytes), h2d_s=h2d, h2d_gb_s=b.nbytes / h2d / 1e9,
                decode_events_s=t_dec, decode_events_gev_s=n / t_dec / 1e9, hist_s=t_hist, hist_gev_s=n / t_hist / 1e9,
                bytes_to_tensor_s=t_e2e, bytes_to_tensor_gev_s=n / t_e2e / 1e9, events_equal=eq, hist_equal=heq)


if __name__ == "__main__" and sys.argv[1] == "digest":
    ev16, cnt, W, H, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    a = np.fromfile(ev16, dtype=EV, count=cnt if cnt else -1)
    json.dump(digest(a, ref_hist(a, W, H)), open(out, "w"))
    sys.exit(0)

if __name__ == "__main__":
    res = []
    out_path = sys.argv[1]
    for item in sys.argv[2:]:
        oes, ref, cnt = item.split(",")
        r = run(oes, ref, int(cnt))
        print(json.dumps(r), flush=True)
        res.append(r)
        json.dump(res, open(out_path, "w"), indent=1)
