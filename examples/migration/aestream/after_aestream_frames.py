import sys
import numpy as np
import event_vision_sdk as evs

np.save(sys.argv[2], evs.repr.count_image(evs.read(sys.argv[1]), polarity="merged").T)
