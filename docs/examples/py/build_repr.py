"""Build event-count, time-surface and voxel-grid representations."""
import sys
import event_vision_sdk

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"
recording = event_vision_sdk.open(path)
events = recording.read()
geo = recording.geometry

img = event_vision_sdk.represent(events, "event_count", geometry=geo)
print(f"event_count shape: {img.shape}")

ts = event_vision_sdk.represent(events, "time_surface", geometry=geo, tau_us=30000)
print(f"time_surface shape: {ts.shape}")

vox = event_vision_sdk.represent(events, "voxel", geometry=geo, bins=10)
print(f"voxel shape: {vox.shape}")
