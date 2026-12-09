import event_vision_sdk as evs

path = "apps/studio/tests/fixtures/hand_wave2_6chunks.raw"
total = 0
for window in evs.open(path).stream(delta_t=50_000):
    total += len(window)
    print(len(window), window["t"][0], window["t"][-1])
events = evs.read(path)
print(total, len(events.window(0, 100_000)))
