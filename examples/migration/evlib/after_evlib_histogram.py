import sys
import numpy as np
import event_vision_sdk as evs

ev = evs.read(sys.argv[1])
t0 = int(ev.t.min())
np.save(sys.argv[2], evs.repr.event_frame_bins(ev, bins=10, window=(t0, t0 + 10 * 50_000)))
