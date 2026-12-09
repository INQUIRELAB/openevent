import numpy as np
import event_vision_sdk as evs

path = "apps/studio/tests/fixtures/hand_wave2_6chunks.raw"
chunks = total = on = 0
for chunk in evs.open(path).stream(n_events=50_000):
    chunks += 1
    total += len(chunk)
    on += int(np.count_nonzero(chunk["p"]))
print(chunks, total, on)
