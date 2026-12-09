"""Read a RAW file and print summary statistics."""
import sys
import event_vision_sdk

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"
recording = event_vision_sdk.open(path)
geo = recording.geometry
if geo is not None:
    width, height = geo
    print(f"geometry: {width}x{height}")
print(f"format:   {recording.format}")

events = recording.read()
print(f"events:   {len(events)}")
print(f"t range:  {events.t[0]} .. {events.t[-1]} us")
print(f"x range:  {events.x.min()} .. {events.x.max()}")

ledger = recording.ledger()
print(f"lost:     {ledger.events_lost}")
