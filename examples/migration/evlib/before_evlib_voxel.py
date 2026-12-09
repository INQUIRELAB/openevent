import sys
import numpy as np
import evlib

events = evlib.load_events(sys.argv[1])
vox = evlib.create_voxel_grid(events, height=480, width=640, n_time_bins=5)
np.save(sys.argv[2], evlib.densify_voxel_grid(vox, n_time_bins=5, height=480, width=640))
