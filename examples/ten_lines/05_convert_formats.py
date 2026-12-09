import tempfile
import numpy as np
import event_vision_sdk as evs

events = evs.read("apps/studio/tests/fixtures/hand_wave2_6chunks.raw")
with tempfile.TemporaryDirectory() as tmp:
    for name, fmt in (("copy.dat", None), ("copy.raw", "evt3"), ("copy.npy", None), ("copy.hdf5", None), ("copy.aedat4", None)):
        evs.write(tmp + "/" + name, events, format=fmt)
        back = evs.read(tmp + "/" + name, geometry=events.geometry if name.endswith("npy") else None)
        print(name, len(back), np.array_equal(back["t"], events["t"]))
