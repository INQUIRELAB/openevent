import glob
import tempfile
import event_vision_sdk as evs

with tempfile.TemporaryDirectory() as root:
    got = evs.datasets.fetch("poker-dvs", root=root, download=True, unpack=True)
    recording = evs.open(sorted(glob.glob(str(got["path"]) + "/*/*.npy"))[0], **evs.datasets.read_options("poker-dvs"))
    events = recording.read()
    print(got["sha256"][:16], got["downloaded"])
    print(recording.format, len(events), events.geometry)
