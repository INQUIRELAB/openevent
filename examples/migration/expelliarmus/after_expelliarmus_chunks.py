import hashlib
import sys

import numpy as np
import event_vision_sdk as evs

fpath, out = sys.argv[1], sys.argv[2]

rows, digests = [], []
for chunk in evs.open(fpath, time_base="absolute").stream(n_events=8192):
    rows.append((len(chunk), chunk["t"][0], chunk["t"][-1]))
    digests.append(hashlib.sha1(np.stack([chunk[k].astype(np.int64) for k in "xypt"]).tobytes()).hexdigest())
np.savez(out, rows=rows, digests=digests)
