import sys
import numpy as np
from aestream import FileInput

events = FileInput(sys.argv[1], (int(sys.argv[3]), int(sys.argv[4]))).load()
np.save(sys.argv[2], events)
