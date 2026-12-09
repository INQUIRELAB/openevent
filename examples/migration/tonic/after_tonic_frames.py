import hashlib
import sys

import numpy as np
import event_vision_sdk as evs
from torch.utils.data import DataLoader

root, out = sys.argv[1], sys.argv[2]
transform = lambda e: evs.repr.frames(evs.ops.denoise_neighbour(e, neighbourhood="cross", window=10000), window_us=3000)
testset = evs.datasets.NMNIST(root, split="test", transform=transform)
testloader = DataLoader(testset, batch_size=10, collate_fn=evs.torch.pad_collate)

digests = []
for frames, targets, *_ in testloader:
    for f in frames.numpy().astype(np.int16):
        n = len(f) - np.argmax(f.reshape(len(f), -1).any(1)[::-1])
        digests.append(hashlib.sha1(f[:n].tobytes()).hexdigest())
np.savez(out, names=testset.files, digests=digests)
