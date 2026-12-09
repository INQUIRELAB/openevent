import event_vision_sdk as evs
detect = evs.models.rvt(variant="base", dataset="1mpx", rvt_root="~/RVT")
windows = detect("etram/val/val_day_004.raw")
for w in windows[::40]:
    keep = w["scores"] >= 0.3
    found = [f"{detect.classes[c]} {s:.2f} at {b.round().astype(int).tolist()}" for b, c, s in zip(w["boxes"][keep], w["labels"][keep], w["scores"][keep])]
    print(f"t={w['t'] / 1e6:7.2f}s  {len(found)} objects  " + "; ".join(found[:3]))
print(f"{len(windows)} windows of 50 ms, boxes in the recording's own pixels")
