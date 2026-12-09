import sys
import numpy as np
import event_vision_sdk as evs

ev = evs.read(sys.argv[1])
n = int(ev.t[-1]) // 10000 + 1
np.save(sys.argv[2], evs.repr.event_frame_bins(ev, bins=n, window=(0, n * 10000)))
