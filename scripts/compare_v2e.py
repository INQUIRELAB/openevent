import argparse
import subprocess
import sys

import numpy as np


def gray_frames(clip, ffmpeg, width, height):
    raw = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", clip, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width)


def lin_log(x):
    x = x.astype(np.float64)
    y = np.where(x <= 20, x * np.log(20) / 20, np.log(np.maximum(x, 1e-9)))
    return np.round(y * 1e8) / 1e8


def reference(frames, theta, dtype):
    logs = lin_log(frames).astype(dtype)
    th = dtype(theta)
    base = logs[0].copy()
    on = np.zeros(frames.shape, np.int64)
    off = np.zeros(frames.shape, np.int64)
    margin = np.full(frames.shape, np.inf)
    for k in range(1, len(frames)):
        diff = logs[k] - base
        n_on = np.floor(np.maximum(diff, 0) / th)
        n_off = np.floor(np.maximum(-diff, 0) / th)
        r = np.abs(diff.astype(np.float64)) / float(th)
        margin[k] = np.where(np.round(r) >= 1, np.abs(r - np.round(r)), np.inf)
        base = (base + n_on.astype(dtype) * th - n_off.astype(dtype) * th).astype(dtype)
        on[k], off[k] = n_on, n_off
    return on, off, margin


def tie_paths(logs, theta, limit=256):
    paths = [(logs[0], [0], [0])]
    for k in range(1, len(logs)):
        grown = []
        for base, on, off in paths:
            diff = logs[k] - base
            r = abs(diff) / theta
            n = np.floor(abs(diff) / theta)
            choices = {int(n)}
            if round(r) >= 1 and abs(r - round(r)) < 1e-9:
                choices |= {int(round(r)), int(round(r)) - 1}
            for c in sorted(choices):
                step = c * theta if diff > 0 else -c * theta
                grown.append((base + step, on + [c if diff > 0 else 0], off + [c if diff < 0 else 0]))
        if len(grown) > limit:
            raise SystemExit(f"more than {limit} tie paths at one pixel; the comparison cannot explain it")
        paths = grown
    return [(np.array(on), np.array(off)) for _, on, off in paths]


def explained(ours, late, logs, theta):
    lo = [np.cumsum(late[0]), np.cumsum(late[1])]
    hi = [np.cumsum(ours[0]), np.cumsum(ours[1])]
    for on, off in tie_paths(logs, theta):
        ref = [np.cumsum(on), np.cumsum(off)]
        if all(((lo[p] <= ref[p]) & (ref[p] <= hi[p])).all() and hi[p][-1] == ref[p][-1] for p in (0, 1)):
            return True
    return False


def binned(t_us, x, y, p, edges_us, shape, side):
    k = np.minimum(np.searchsorted(edges_us, t_us, side=side), len(edges_us) - 1)
    on = np.zeros(shape, np.int64)
    off = np.zeros(shape, np.int64)
    np.add.at(on, (k[p == 1], y[p == 1], x[p == 1]), 1)
    np.add.at(off, (k[p == 0], y[p == 0], x[p == 0]), 1)
    return on, off


def gap(a, b):
    d = np.abs(a[0] - b[0]).sum() + np.abs(a[1] - b[1]).sum()
    cells = int(((a[0] != b[0]) | (a[1] != b[1])).sum())
    return int(d), cells, int(a[0].sum() + a[1].sum() - b[0].sum() - b[1].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--v2e", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--width", type=int, default=346)
    ap.add_argument("--height", type=int, default=260)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--theta", type=float, default=0.2)
    a = ap.parse_args()
    frames = gray_frames(a.clip, a.ffmpeg, a.width, a.height)
    n = len(frames)
    shape = frames.shape
    edges_us = np.round(np.arange(n) * 1e6 / a.fps).astype(np.int64)
    z = np.load(a.ours)["events"]
    ours = binned(z["t"].astype(np.int64), z["x"].astype(np.int64), z["y"].astype(np.int64), z["p"].astype(np.int64), edges_us, shape, "left")
    late = binned(z["t"].astype(np.int64), z["x"].astype(np.int64), z["y"].astype(np.int64), z["p"].astype(np.int64), edges_us, shape, "right")
    v = np.loadtxt(a.v2e, comments="#", ndmin=2)
    v_t = np.round(v[:, 0] * 1e6).astype(np.int64)
    v2e = binned(v_t, v[:, 1].astype(np.int64), v[:, 2].astype(np.int64), (v[:, 3] > 0).astype(np.int64), edges_us + 1, shape, "left")
    *r64, m64 = reference(frames, a.theta, np.float64)
    *r32, _ = reference(frames, a.theta, np.float32)
    total = lambda c: (int(c[0].sum() + c[1].sum()), int(c[0].sum()), int(c[1].sum()))
    print(f"frames={n} geometry={a.width}x{a.height} theta={a.theta}")
    for name, c in [("event_vision_sdk", ours), ("v2e 1.7.0", v2e), ("reference float64", r64), ("reference float32", r32)]:
        t, on, off = total(c)
        print(f"{name:18s} events={t} on={on} off={off}")
    for name, x, y in [("event_vision_sdk - reference float64", ours, r64), ("v2e - reference float32", v2e, r32), ("reference float64 - float32", r64, r32), ("event_vision_sdk - v2e", ours, v2e)]:
        d, cells, net = gap(x, y)
        print(f"{name:30s} net={net:+d} abs_events={d} differing (interval, pixel) cells={cells}")
    d1, _, _ = gap(ours, r64)
    d2, _, _ = gap(v2e, r32)
    cum = lambda c: np.cumsum(c, axis=0)
    fits = np.ones(shape[1:], bool)
    for pol in (0, 1):
        lo, hi, ref = cum(late[pol]), cum(ours[pol]), cum(r64[pol])
        fits &= ((lo <= ref) & (ref <= hi)).all(axis=0) & (hi[-1] == ref[-1])
    bad = ~fits
    logs64 = lin_log(frames)
    yy, xx = np.nonzero(bad)
    tie = np.zeros(shape[1:], bool)
    for y_, x_ in zip(yy, xx):
        own = lambda c: (c[0][:, y_, x_], c[1][:, y_, x_])
        tie[y_, x_] = explained(own(ours), own(late), logs64[:, y_, x_], a.theta)
    cell = (ours[0] != r64[0]) | (ours[1] != r64[1])
    unexplained = int((bad & ~tie).sum())
    print(f"pixels whose events match the float64 reference once events at a frame-boundary time are allowed on either side of it: {int(fits.sum())} of {fits.size}; differing pixels: {int(bad.sum())}, of which reproduced by resolving that pixel's own threshold ties (|step| / theta within 1e-9 of a nonzero integer) the other way: {int(tie.sum())}, unexplained: {unexplained}")
    print(f"events on a frame-boundary time: {int((late[0] != ours[0]).sum() + (late[1] != ours[1]).sum())} binning differences between the two sides")
    accounted = d2 == 0 and unexplained == 0
    if accounted:
        print("every event accounted: v2e equals the float32 reference in every (interval, pixel, polarity) cell, and every event_vision_sdk event equals the float64 reference except at frame-boundary times and at ties of the same pixel")
    else:
        print(f"NOT ACCOUNTED: {unexplained} pixels differ from the float64 reference without a boundary time or a tie of their own; {d1} events differ from the float64 reference, {d2} from the float32 reference")
    k = np.array([int(np.nonzero(cell[:, y_, x_])[0][0]) if cell[:, y_, x_].any() else 0 for y_, x_ in zip(yy, xx)], int)
    for i in range(min(len(k), 20)):
        print(f"  differing pixel, first interval {k[i]} pixel ({xx[i]},{yy[i]}): on {ours[0][k[i], yy[i], xx[i]]} vs {r64[0][k[i], yy[i], xx[i]]}, off {ours[1][k[i], yy[i], xx[i]]} vs {r64[1][k[i], yy[i], xx[i]]}, grey {frames[k[i]-1, yy[i], xx[i]]} -> {frames[k[i], yy[i], xx[i]]}, margin {m64[k[i], yy[i], xx[i]]:.3g}, {'own tie' if tie[yy[i], xx[i]] else 'UNEXPLAINED'}")
    sys.exit(0 if accounted else 1)

if __name__ == "__main__":
    main()
