import event_vision_sdk as evs

events = evs.read("apps/studio/tests/fixtures/hand_wave2_6chunks.raw")
counts = evs.represent(events, "histogram")
voxels = evs.represent(events, "voxel_grid", bins=5)
frames = evs.to_frames(events, fps=30)
print(counts.shape, counts.dtype, int(counts.sum()))
print(voxels.shape, voxels.dtype)
print(frames.shape, frames.dtype)
