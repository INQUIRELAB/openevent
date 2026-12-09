import event_vision_sdk as evs
root = "etram_small/"
val = evs.datasets.Detection(root + "val", split="val", num_classes=3, downsample=2, every=10)
model = evs.models.detector(val.num_classes, val.in_channels, weights=root + "etram_detector_r34.pt")
result = evs.metrics.detection_map(model, val)
print(f"eTraM val mAP {result['map']:.4f}  mAP50 {result['map_50']:.4f}  ({len(val)} val windows)")
