import sys

import numpy as np
from expelliarmus import Wizard

fpath, encoding, out = sys.argv[1], sys.argv[2], sys.argv[3]
np.save(out, Wizard(encoding=encoding).read(fpath))
