"""Show which arrays of a read are read-only and which copies are writable."""
import sys
import event_vision_sdk

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"
events = event_vision_sdk.open(path).read()

print(f"events.records writable:         {events.records.flags.writeable}")
print(f"events.x writable:               {events.x.flags.writeable}")
print(f"events.copy().x writable:        {events.copy().x.flags.writeable}")
print(f"events.records.copy() writable:  {events.records.copy().flags.writeable}")
print(f"events.x.copy() writable:        {events.x.copy().flags.writeable}")
