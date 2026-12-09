import hashlib
import sys

import numpy as np
import tonic

root, out = sys.argv[1], sys.argv[2]
testset = tonic.datasets.NMNIST(save_to=root, train=False)

digests, counts, targets = [], [], []
for events, target in testset:
    columns = np.stack([events[k].astype(np.int64) for k in ("x", "y", "t", "p")])
    digests.append(hashlib.sha1(columns.tobytes()).hexdigest())
    counts.append(len(events))
    targets.append(target)
np.savez(out, names=testset.data, digests=digests, counts=counts, targets=targets)
