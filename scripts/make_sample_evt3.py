import sys
import numpy as np
import event_vision_sdk as ue

W, H = 304, 240
rng = np.random.default_rng(20261123)
rows = []
for k in range(500):
    t0 = k * 1000
    cx, cy = 40 + 0.4 * k, 120 + 40 * np.sin(k / 80)
    for e in range(52):
        side = rng.integers(4)
        u = rng.uniform(-1, 1)
        x = cx + (30 if side == 0 else -30 if side == 1 else 30 * u)
        y = cy + (20 if side == 2 else -20 if side == 3 else 20 * u)
        p = 1 if side in (0, 2) else 0
        rows.append((int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1)), p, t0 + 500 * int(rng.integers(2))))
    for e in range(4):
        rows.append((int(rng.integers(W)), int(rng.integers(H)), int(rng.integers(2)), t0 + int(rng.integers(1000))))
for i in range(300):
    rows.append((250, 30, 1, 100_000 + i * 150))
ev = np.zeros(len(rows), dtype=np.dtype(ue.EVENT_DTYPE))
a = np.array(rows, dtype=np.int64)
order = np.lexsort((a[:, 0], a[:, 1], a[:, 2], a[:, 3]))
a = a[order]
ev["x"], ev["y"], ev["p"], ev["t"] = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
n = ue.write_raw(sys.argv[1], ev, format="evt3", geometry=(W, H))
print(len(ev), n)
