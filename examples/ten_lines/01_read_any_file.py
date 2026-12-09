import event_vision_sdk as evs

paths = ["apps/studio/tests/fixtures/hand_wave2_6chunks.raw",
         "crates/unievent-aedat/fixtures/sample_small.aedat4",
         "crates/unievent-hdf5/fixtures/tiny_1.hdf5"]
for path in paths:
    recording = evs.open(path)
    events = recording.read()
    print(recording.format, len(events), events.geometry)
