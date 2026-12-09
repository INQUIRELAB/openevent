"""Stream events as columns, in slices of a fixed number of events."""
import sys
import event_vision_sdk

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"
recording = event_vision_sdk.open(path)

with recording.stream(n_events=100_000, layout="soa") as stream:
    for chunk in stream:
        print(f"  chunk: {len(chunk)} events, t0={chunk.t[0]}")
