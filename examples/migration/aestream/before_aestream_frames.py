import sys
import numpy as np
from aestream import FileInput

frames = []
with FileInput(sys.argv[1], (int(sys.argv[3]), int(sys.argv[4])), ignore_time=True) as stream:
    while stream.is_streaming():
        frames.append(stream.read())
    frames.append(stream.read())
np.save(sys.argv[2], np.sum(frames, axis=0))
