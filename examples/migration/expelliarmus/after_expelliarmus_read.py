import sys

import numpy as np
import event_vision_sdk as evs

fpath, out = sys.argv[1], sys.argv[2]
np.save(out, evs.read(fpath, time_base="absolute"))
