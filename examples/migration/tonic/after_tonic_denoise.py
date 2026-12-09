import hashlib
import sys

import numpy as np
import event_vision_sdk as evs

root, out = sys.argv[1], sys.argv[2]
denoise = lambda e: evs.ops.denoise_neighbour(e, neighbourhood="cross", window=10000)
testset = evs.datasets.NMNIST(root, split="test", transform=denoise)

digests, counts = [], []
for events, target in testset:
    columns = np.stack([events[k].astype(np.int64) for k in ("x", "y", "t", "p")])
    digests.append(hashlib.sha1(columns.tobytes()).hexdigest())
    counts.append(len(events))
np.savez(out, names=testset.files, digests=digests, counts=counts)
