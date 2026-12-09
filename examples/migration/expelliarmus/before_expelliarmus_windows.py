import hashlib
import sys

import numpy as np
from expelliarmus import Wizard

fpath, encoding, out = sys.argv[1], sys.argv[2], sys.argv[3]

rows, digests = [], []
for chunk in Wizard(encoding=encoding, fpath=fpath, time_window=5).read_time_window():
    rows.append((len(chunk), chunk["t"][0], chunk["t"][-1]))
    digests.append(hashlib.sha1(np.stack([chunk[k].astype(np.int64) for k in "xypt"]).tobytes()).hexdigest())
np.savez(out, rows=rows, digests=digests)
