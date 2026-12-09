import event_vision_sdk as evs

fixtures = "crates/unievent-raw/fixtures/"
for name in ("fault_detect_evt3_control.raw", "fault_detect_evt3_duplicate_chunk.raw"):
    receipt = evs.diagnose(fixtures + name).receipt
    print(name)
    print(receipt["explain"])
