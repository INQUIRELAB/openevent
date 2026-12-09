import os
import sys
import time

import numpy as np

MIN_SECS = 0.1


def reference(words):
    typ = words >> 28
    cd = typ <= 1
    x = (words >> 11) & 0x7FF
    y = words & 0x7FF
    return int(x[cd].sum()) + int(y[cd].sum()) + int(np.count_nonzero(typ == 8))


def per_iter(f, reps):
    t0 = time.perf_counter()
    n = 0
    for _ in range(reps):
        n = f()
    return (time.perf_counter() - t0) / reps, n


def reps_for(f):
    per_iter(f, 1)
    t, _ = per_iter(f, 1)
    return max(1, min(100_000, int(MIN_SECS / max(t, 1e-9)) + 1))


def main():
    args = sys.argv[1:]
    rounds = int(args[args.index("--rounds") + 1])
    files = [a.split("=", 1) for a in args if "=" in a]
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    import event_vision_sdk as ue

    def whole(path):
        return len(ue.read(path))

    def chunks(path):
        n = 0
        for ch in ue.open(path).stream():
            n += len(ch["t"])
        return n

    for name, path in files:
        with open(path, "rb") as f:
            raw = f.read()
        words = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<u4")
        ref = lambda: reference(words)
        paths = [("python_whole", lambda: whole(path)), ("python_chunks", lambda: chunks(path))]
        kr = reps_for(ref)
        ks = [reps_for(f) for _, f in paths]
        for r in range(rounds):
            for (label, f), k in zip(paths, ks):
                a, _ = per_iter(ref, kr)
                t, n = per_iter(f, k)
                b, _ = per_iter(ref, kr)
                print(f"{name}\t{label}\t{r}\t{(a + b) / 2:.9f}\t{t:.9f}\t{n}", flush=True)


main()
