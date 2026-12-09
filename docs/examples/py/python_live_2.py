"""Stop a live session early, read its ledger, and see what Python does not read."""
import sys

import event_vision_sdk as evs

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"

print(f"camera node present: {evs.live.available('/dev/video0')}")

# Paced by the recording's own event times (speed 1 takes its span; pacing="frames" gives the old one frame per
# 4 ms), stopped after the first window.
with evs.live.replay(path, max_words=256) as cam:
    for events in cam.stream(delta_t=1_000):
        print(f"first window: {len(events)} events")
        break
print(f"done after the with block: {cam.done}, frames decoded: {cam.frames}")

ledger = cam.ledger()
for r in ledger.records:
    print(f"  {r.stage}/{r.cause}: events {r.events}")
h = cam.health()
print(f"tail {h['tail']}, clean {cam.clean}, ledger_clean {cam.ledger_clean}")
print(f"csi2: {h['csi2']}")

try:
    evs.live.Camera(csi2_regs="auto")
except NotImplementedError as e:
    print(f"Camera(csi2_regs=...): NotImplementedError: {e}")
