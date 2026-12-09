import sys
import event_vision_sdk as evs

path = sys.argv[1]
rec = evs.open(path)
events = rec.read()
print(f"{len(events)} events from a {rec.format} file, sensor {rec.geometry[0]}x{rec.geometry[1]}")
windows = sum(1 for _ in evs.open(path).stream(delta_t=10_000))
voxel = evs.represent(events, "voxel_grid", geometry=rec.geometry, bins=5)
print(f"{windows} windows of 10 ms; voxel grid {voxel.shape} {voxel.dtype}")
