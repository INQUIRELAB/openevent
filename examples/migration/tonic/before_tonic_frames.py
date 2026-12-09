import hashlib
import sys

import numpy as np
import tonic
from torch.utils.data import DataLoader

root, out = sys.argv[1], sys.argv[2]
denoise = tonic.transforms.Denoise(filter_time=10000)
to_frame = tonic.transforms.ToFrame(sensor_size=tonic.datasets.NMNIST.sensor_size, time_window=3000)
testset = tonic.datasets.NMNIST(save_to=root, train=False, transform=tonic.transforms.Compose([denoise, to_frame]))
testloader = DataLoader(testset, batch_size=10, collate_fn=tonic.collation.PadTensors(batch_first=True))

digests = []
for frames, targets in testloader:
    for f in frames.numpy().astype(np.int16):
        n = len(f) - np.argmax(f.reshape(len(f), -1).any(1)[::-1])
        digests.append(hashlib.sha1(f[:n].tobytes()).hexdigest())
np.savez(out, names=testset.data, digests=digests)
