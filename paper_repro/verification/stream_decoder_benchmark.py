"""Linux-only single-arm worker and parity benchmark for single-core event decoding.

Compares OpenEvent (event_vision_sdk) and OpenEB 5.2.0 sequential 50 ms decoding and
reused-buffer CPU histogram builds under the default glibc allocator, recording
latency percentiles, minor page faults, peak RSS and SHA-256 parity digests.
"""
import argparse
import ctypes
import hashlib
import json
import os
import resource
import time

import numpy as np

D = 50_000
BINS = 10


class MallInfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


_libc = ctypes.CDLL("libc.so.6")
_libc.mallinfo2.restype = MallInfo2


def hblks():
    return int(_libc.mallinfo2().hblks)


def minflt():
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt


def openeb_windows(path):
    from metavision_core.event_io import EventsIterator
    it = EventsIterator(path, mode="delta_t", delta_t=D)
    h, w = it.get_size()
    return (h, w), iter(it)


def oe_windows(path):
    import event_vision_sdk as e
    kw = {}
    if os.environ.get("OE_CHUNK_BYTES"):
        kw["chunk_bytes"] = int(os.environ["OE_CHUNK_BYTES"])
    r = e.open(path, **kw)
    g = r.geometry
    h, w = (g.height, g.width) if hasattr(g, "height") else (g[1], g[0]) if len(g) == 2 else g
    return (int(h), int(w)), iter(r.stream(delta_t=D, skip_empty=False, layout="aos"))


def cols(ev):
    return ev["x"], ev["y"], ev["p"], ev["t"]


def ds_of(w):
    return 1 if w >= 1000 else 0


class NoBuild:
    def __init__(self, h, w):
        pass

    def __call__(self, ev):
        return int(ev["t"][0]) // D * D, np.int64(ev["t"][-1])


class CpuFresh:
    def __init__(self, h, w):
        self.s = ds_of(w)
        self.h, self.w = h >> self.s, w >> self.s
        self.n = 2 * BINS * self.h * self.w

    def __call__(self, ev):
        x, y, p, t = cols(ev)
        x, y = x >> self.s, y >> self.s
        t0 = (int(t[0]) // D) * D
        b = ((t.astype(np.int64) - t0) * BINS) // D
        idx = ((b * 2 + p.astype(np.int64)) * self.h + y.astype(np.int64)) * self.w + x.astype(np.int64)
        return t0, np.bincount(idx, minlength=self.n).astype(np.int32).reshape(BINS, 2, self.h, self.w)


class CpuReuse:
    def __init__(self, h, w):
        self.s = ds_of(w)
        self.h, self.w = h >> self.s, w >> self.s
        self.out = np.zeros((BINS, 2, self.h, self.w), dtype=np.int32)
        self.flat = self.out.reshape(-1)
        self.cap = 0
        self.grow(1 << 16)

    def grow(self, n):
        cap = max(n, 2 * self.cap)
        self.idx, self.tmp, self.cap = np.empty(cap, np.int64), np.empty(cap, np.int64), cap

    def __call__(self, ev):
        n = len(ev)
        if n > self.cap:
            self.grow(n)
        x, y, p, t = cols(ev)
        idx, tmp = self.idx[:n], self.tmp[:n]
        t0 = (int(t[0]) // D) * D
        np.subtract(t, t0, out=idx, casting="unsafe")
        idx *= BINS
        idx //= D
        idx *= 2
        tmp[...] = p
        idx += tmp
        idx *= self.h
        tmp[...] = y
        tmp >>= self.s
        idx += tmp
        idx *= self.w
        tmp[...] = x
        tmp >>= self.s
        idx += tmp
        self.out.fill(0)
        np.add.at(self.flat, idx, 1)
        return t0, self.out


BUILDERS = {"dec": NoBuild, "cpu": CpuFresh, "cpur": CpuReuse}


def run_pass(arm, path, timed, trace=False):
    lib, dev = arm.split("_")
    (h, w), it = (openeb_windows if lib == "openeb" else oe_windows)(path)
    builder = BUILDERS[dev](h, w)
    lat_dec, lat_tot, chk = [], [], hashlib.sha256()
    flt_dec = flt_bld = 0
    hb_max = 0
    n_win = n_nonempty = n_ev = 0
    first_ms = None
    t_start = time.perf_counter()
    while True:
        f0 = minflt() if trace else 0
        a = time.perf_counter()
        try:
            ev = next(it)
        except StopIteration:
            break
        b = time.perf_counter()
        f1 = minflt() if trace else 0
        n_win += 1
        if len(ev):
            t0, ten = builder(ev)
            n_nonempty += 1
            n_ev += len(ev)
            if timed is False:
                arr = np.asarray(ten)
                chk.update(np.int64(t0).tobytes())
                chk.update(np.ascontiguousarray(arr).tobytes())
        c = time.perf_counter()
        if trace:
            f2 = minflt()
            flt_dec += f1 - f0
            flt_bld += f2 - f1
            hb_max = max(hb_max, hblks())
        if first_ms is None:
            first_ms = (c - t_start) * 1e3
        lat_dec.append((b - a) * 1e3)
        lat_tot.append((c - a) * 1e3)
    wall = time.perf_counter() - t_start
    return dict(h=h, w=w, windows=n_win, nonempty=n_nonempty, events=n_ev, wall_s=wall, first_ms=first_ms,
                lat_dec_ms=lat_dec, lat_tot_ms=lat_tot, chk=chk.hexdigest() if timed is False else None,
                minflt_decode=flt_dec, minflt_build=flt_bld, hblks_max=hb_max)


def pct(v, q):
    return float(np.percentile(np.asarray(v), q)) if v else None


def env_audit():
    return {k: v for k, v in os.environ.items() if k.startswith(("MALLOC_", "GLIBC_TUNABLES", "LD_PRELOAD", "EVENT_VISION_SDK_", "OE_CHUNK"))}


def worker(args):
    arm = args.arm
    run_pass(arm, args.file, True)
    r = run_pass(arm, args.file, True, trace=args.trace)
    wall = r["wall_s"]
    res = dict(arm=arm, file=args.file, h=r["h"], w=r["w"], windows=r["windows"], nonempty=r["nonempty"], events=r["events"],
               wall_s=wall, win_per_s=r["windows"] / wall, mev_per_s=r["events"] / wall / 1e6,
               lat_ms=dict(p50=pct(r["lat_tot_ms"], 50), p95=pct(r["lat_tot_ms"], 95), p99=pct(r["lat_tot_ms"], 99), max=max(r["lat_tot_ms"])),
               lat_decode_ms=dict(p50=pct(r["lat_dec_ms"], 50), p95=pct(r["lat_dec_ms"], 95), p99=pct(r["lat_dec_ms"], 99)),
               first_window_ms=r["first_ms"], peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               env_audit=env_audit(), affinity=sorted(os.sched_getaffinity(0)))
    if args.trace:
        res.update(minflt_decode_per_win=r["minflt_decode"] / max(r["windows"], 1), minflt_build_per_win=r["minflt_build"] / max(r["nonempty"], 1), hblks_max=r["hblks_max"])
    print("RESULT " + json.dumps(res), flush=True)


def parity(args):
    out = {}
    for arm in args.arms.split(","):
        r = run_pass(arm, args.file, False)
        out[arm] = dict(windows=r["windows"], nonempty=r["nonempty"], events=r["events"], chk=r["chk"], h=r["h"], w=r["w"])
    print("PARITY " + json.dumps(out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="worker")
    ap.add_argument("--arm")
    ap.add_argument("--arms")
    ap.add_argument("--file")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()
    (parity if a.mode == "parity" else worker)(a)
