# OpenEB reference dump: every CD event decoded by OpenEB's EventsIterator (metavision_core, file mode, default time
# shifting), written as 16-byte EventCD records: u16 x, u16 y, i16 p, 2 zero bytes, i64 t (little endian). Same
# layout as the x86 reference harness and `event_vision_sdk dump-evcd`, so sha256 of the two files compares the decodes
# event by event, in order. usage: python3 openeb_evcd.py <file.raw> <out.evcd>   (never opens the camera)
import sys
import numpy as np
from metavision_core.event_io import EventsIterator

REC = np.dtype({"names": ["x", "y", "p", "t"], "formats": ["<u2", "<u2", "<i2", "<i8"], "offsets": [0, 2, 4, 8], "itemsize": 16})
n = 0
with open(sys.argv[2], "wb") as f:
    for ev in EventsIterator(sys.argv[1], delta_t=100000):
        if ev.size:
            r = np.zeros(ev.size, dtype=REC)  # zeroed, so the 2 pad bytes are 0
            for k in ("x", "y", "p", "t"):
                r[k] = ev[k]
            f.write(r.tobytes())
            n += ev.size
print(f"openeb_evcd n={n} out={sys.argv[2]}")
