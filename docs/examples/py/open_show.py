import os
import shutil
import sys
import tempfile

import numpy as np
import event_vision_sdk as evs

src = sys.argv[1] if len(sys.argv) > 1 else "apps/studio/tests/fixtures/hand_wave2_6chunks.raw"
rec = evs.open(src)
print("source:", type(rec).__name__, "live" if rec.is_live else "finite", rec.geometry, "duration_us", rec.duration)
ev = rec.read()
print("events:", len(ev))
frames = evs.to_frames(rec, fps=30)
print("frames:", frames.shape, frames.dtype)
out = tempfile.mkdtemp()
shown = evs.show(rec, backend="png", out_dir=os.path.join(out, "frames"), fps=30)
print("png frames:", len(os.listdir(shown)))
evs.write(os.path.join(out, "hand_wave2_6chunks.npz"), ev)
back = evs.open(os.path.join(out, "hand_wave2_6chunks.npz")).read()
print("converted:", len(back), "equal" if np.array_equal(np.asarray(back), np.asarray(ev)) else "different")
counts = evs.represent(ev, "event_count", geometry=rec.geometry)
print("event_count:", counts.shape, int(counts.sum()))
print("schemes:", " ".join(s["scheme"] for s in evs.sources()))
shutil.rmtree(out)
