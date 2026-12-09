import event_vision_sdk as evs
root = "nmnist_registry"
train, test = evs.datasets.NMNIST(root, split="train"), evs.datasets.NMNIST(root, split="test")
model = evs.models.classifier(10, train.in_channels, small=True)
evs.models.fit(model, train, epochs=5, batch_size=256, lr=2e-3)
print(f"N-MNIST test accuracy {evs.metrics.accuracy(model, test):.4f} ({len(train)} train, {len(test)} test samples)")
