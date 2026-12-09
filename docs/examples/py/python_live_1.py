"""Lane policies of a live session: what a slow loop costs under each one."""
import sys
import time

import event_vision_sdk as evs

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"

for policy in ["required", "required_gap", "drop_oldest"]:
    # A recorded GenX320 file through the live session path, unpaced and not waiting for the lane, as a camera
    # does, with a small lane.
    cam = evs.live.replay(path, speed=0, max_words=32, policy=policy, credits=8, backpressure=False)
    raised = "no"
    try:
        for events in cam.stream(n_events=500):
            time.sleep(0.002)  # a slow loop: the capture runs ahead of it
    except evs.ReadError:
        raised = "ReadError"
    ledger = cam.stop()
    h = cam.health()
    queue = [r for r in ledger.records if r.cause == "QueueOverflow"]
    print(f"{policy}: the stream raised {raised}")
    print(f"  ended {h['ended']}, lane lost seqs: {int(h['lane_lost']) > 0}, "
          f"uncertain after a seq: {h['lane_uncertain_after'] != 'None'}")
    print(f"  ledger QueueOverflow records: {len(queue)}, clean: {cam.clean}")
