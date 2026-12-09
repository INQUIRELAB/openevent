import event_vision_sdk as evs
root = "fred/"
train = evs.datasets.Detection(root + "seq_trainval", downsample=2, every=5)
val = evs.datasets.Detection(root + "seq", split="val", num_classes=train.num_classes, downsample=2, every=20)
model = evs.models.detector(train.num_classes, train.in_channels)
evs.models.fit(model, train, epochs=6, batch_size=32)
result = evs.metrics.detection_map(model, val)
print(f"FRED val mAP {result['map']:.4f}  mAP50 {result['map_50']:.4f}  ({len(train)} train, {len(val)} val windows)")
