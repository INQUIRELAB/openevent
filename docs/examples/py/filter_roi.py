"""Filter events with a region of interest, a pixel mask and a background-activity filter."""
import sys
import numpy as np
import event_vision_sdk

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"
recording = event_vision_sdk.open(path)
events = recording.read()
width, height = events.geometry

roi = (100, 50, 200, 100)  # x, y, width, height
mask = np.zeros((roi[3], roi[2]), dtype=bool)  # one entry per ROI pixel
mask[:10, :10] = True  # True switches a pixel off


def new_filter():
    return event_vision_sdk.Filter(
        width,
        height,
        roi=roi,
        mask=mask,
        baf={"neighbourhood": "cross", "min_support": 1, "window": 1000},
    )


flt = new_filter()
filtered = flt.apply(events)
print(f"apply: kept {len(filtered)} of {len(events)}")
print(f"counts: {flt.counts}")

# A filter keeps its state between calls, so a second pass needs a new filter.
keep = new_filter().run(events)
kept = events.records[keep]
print(f"run: kept {len(kept)} of {len(keep)}")
