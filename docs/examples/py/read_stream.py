"""Stream events from a RAW file in time windows."""
import sys
import event_vision_sdk

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"
recording = event_vision_sdk.open(path)

total = 0
with recording.stream(delta_t=100_000) as stream:
    for i, chunk in enumerate(stream):
        if i < 3:
            print(f"  chunk {i}: {len(chunk)} events, t0={chunk['t'][0]}")
        total += len(chunk)
    triggers = stream.triggers()
    print(f"trigger keys: {list(triggers.keys())}")
print(f"total events: {total}")
