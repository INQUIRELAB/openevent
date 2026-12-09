import sys
import numpy as np
import event_vision_sdk as evs

rec = evs.open(sys.argv[1])
hists = [evs.repr.count_image(w, geometry=rec.geometry) for w in rec.stream(delta_t=10000, start_ts=0, skip_empty=False)]
np.save(sys.argv[2], np.stack(hists))
