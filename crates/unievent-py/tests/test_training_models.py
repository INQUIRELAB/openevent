import os

import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)
pytest.importorskip("torchvision", exc_type=ImportError)
import event_vision_sdk as ue


def boxes_dataset(n=8, c=20, h=64, w=96):
    g = torch.Generator().manual_seed(0)
    items = []
    for i in range(n):
        x = torch.zeros(c, h, w)
        x0, y0 = 8 + 4 * i, 10 + 2 * i
        x[:, y0:y0 + 24, x0:x0 + 30] = torch.randint(1, 10, (c, 24, 30), generator=g).float()
        items.append((x, {"boxes": torch.tensor([[x0, y0, x0 + 30, y0 + 24]], dtype=torch.float32), "labels": torch.tensor([i % 2])}))
    return items


def test_collate_detection_keeps_per_image_targets():
    items = boxes_dataset(3)
    images, targets = ue.torch.collate_detection(items)
    assert len(images) == 3 and torch.equal(images[1], items[1][0])
    assert all(torch.equal(targets[2][k], v) for k, v in items[2][1].items())


def test_detector_takes_event_channels_without_resizing():
    model = ue.models.detector(2, 20, backbone="resnet18", pretrained=False)
    items = boxes_dataset(2)
    model.train()
    losses = model([x for x, _ in items], [t for _, t in items])
    assert set(losses) == {"classification", "bbox_regression", "bbox_ctrness"} and all(torch.isfinite(v) for v in losses.values())
    model.eval()
    with torch.no_grad():
        out = model([items[0][0]])
    assert set(out[0]) == {"boxes", "scores", "labels"}
    assert model.backbone.body.conv1[1].in_channels == 20
    with torch.no_grad():
        assert torch.equal(model([items[0][0].to(torch.uint8)])[0]["scores"], out[0]["scores"])


def test_fit_and_detection_map_run_on_cpu():
    items = boxes_dataset(4)
    model = ue.models.fit(ue.models.detector(2, 20, backbone="resnet18", pretrained=False), items, epochs=1, batch_size=2, workers=0, device="cpu")
    assert not model.training
    result = ue.metrics.detection_map(model, items, batch_size=2, workers=0)
    assert {"map", "map_50", "map_75"} <= set(result) and -1 <= result["map"] <= 1


def test_detector_weights_restore_a_saved_model(tmp_path):
    model = ue.models.detector(2, 20, backbone="resnet18", pretrained=False)
    torch.nn.init.normal_(model.head.classification_head.cls_logits.bias)
    torch.save(model.state_dict(), tmp_path / "det.pt")
    again = ue.models.detector(2, 20, backbone="resnet18", weights=tmp_path / "det.pt")
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values()))
    x = boxes_dataset(1)[0][0]
    with torch.no_grad():
        assert torch.equal(again.eval()([x])[0]["scores"], model.eval()([x])[0]["scores"])
    with pytest.raises(RuntimeError):
        ue.models.detector(3, 20, backbone="resnet18", weights=tmp_path / "det.pt")

class Oracle(torch.nn.Module):
    def __init__(self, items):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.answers = {x.numpy().tobytes(): t for x, t in items}

    def forward(self, images):
        found = [self.answers[x.cpu().numpy().tobytes()] for x in images]
        return [{**t, "scores": torch.ones(len(t["labels"]))} for t in found]


def test_detection_map_of_the_ground_truth_is_one():
    items = boxes_dataset(4)
    assert ue.metrics.detection_map(Oracle(items), items, batch_size=2, workers=0)["map"] == 1.0


def test_classifier_small_stem_and_accuracy():
    model = ue.models.classifier(10, 2, small=True)
    assert model(torch.zeros(3, 2, 34, 34)).shape == (3, 10)
    assert model.conv1[1].stride == (1, 1) and isinstance(model.maxpool, torch.nn.Identity)
    items = [(torch.full((2, 34, 34), float(i % 2)), i % 2) for i in range(16)]
    ue.models.fit(model, items, epochs=20, batch_size=8, workers=0, lr=1e-2, device="cpu")
    assert ue.metrics.accuracy(model, items, batch_size=8, workers=0) == 1.0


def test_a_non_resnet_backbone_is_refused():
    with pytest.raises(ValueError, match="ResNet"):
        ue.models.classifier(10, 2, backbone="vgg11")


@pytest.mark.parametrize("allowed, want", [({0, 1, 2, 3}, 4), (set(range(12)), 8), ({5}, 1)])
def test_default_workers_follow_cpu_affinity(monkeypatch, allowed, want):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: allowed, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert ue.models._default_workers() == want


def test_default_workers_fall_back_to_cpu_count_without_affinity(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 3)
    assert ue.models._default_workers() == 3


def test_fit_and_accuracy_use_the_affinity_worker_count(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    items = [(torch.full((2, 34, 34), float(i % 2)), i % 2) for i in range(8)]
    lines = []
    ue.models.fit(ue.models.classifier(10, 2, small=True), items, epochs=1, batch_size=4, device="cpu", log=lines.append)
    assert "2 loader workers" in lines[0]
    seen = []
    real = torch.utils.data.DataLoader
    monkeypatch.setattr(torch.utils.data, "DataLoader", lambda *a, **k: seen.append(k["num_workers"]) or real(*a, **{**k, "num_workers": 0}))
    ue.metrics.accuracy(ue.models.classifier(10, 2, small=True), items, batch_size=4)
    assert seen == [2]
