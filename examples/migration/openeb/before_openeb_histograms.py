import sys
import numpy as np
from metavision_core.event_io import EventsIterator

it = EventsIterator(input_path=sys.argv[1], delta_t=10000)
height, width = it.get_size()
hists = []
for evs in it:
    h = np.zeros((2, height, width), dtype=np.int32)
    np.add.at(h, (evs["p"], evs["y"], evs["x"]), 1)
    hists.append(h)
np.save(sys.argv[2], np.stack(hists))
