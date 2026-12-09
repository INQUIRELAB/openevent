"""Filter events with a background-activity filter."""
import sys
import event_vision_sdk

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"
recording = event_vision_sdk.open(path)
events = recording.read()
width, height = recording.geometry

flt = event_vision_sdk.Filter(
    width,
    height,
    baf={
        "neighbourhood": "cross",
        "min_support": 1,
        "window": 1000,
    },
)
filtered = flt.apply(events)
print(f"kept: {len(filtered)} of {len(events)}")
