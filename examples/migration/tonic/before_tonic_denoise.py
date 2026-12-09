import hashlib
import sys

import numpy as np
import tonic

root, out = sys.argv[1], sys.argv[2]
testset = tonic.datasets.NMNIST(save_to=root, train=False, transform=tonic.transforms.Denoise(filter_time=10000))

digests, counts = [], []
for events, target in testset:
    columns = np.stack([events[k].astype(np.int64) for k in ("x", "y", "t", "p")])
    digests.append(hashlib.sha1(columns.tobytes()).hexdigest())
    counts.append(len(events))
np.savez(out, names=testset.data, digests=digests, counts=counts)
