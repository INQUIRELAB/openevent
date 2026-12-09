import pytest

resource = pytest.importorskip("resource", exc_type=ImportError)
torch = pytest.importorskip("torch", exc_type=ImportError)
pytest.importorskip("torchmetrics", exc_type=ImportError)
pytest.importorskip("pycocotools", exc_type=ImportError)
import event_vision_sdk as ue


class Windows(torch.utils.data.Dataset):
    def __len__(self):
        return 300

    def __getitem__(self, index):
        return torch.zeros(2, 8, 8), {"boxes": torch.tensor([[0.0, 0.0, 4.0, 4.0]]), "labels": torch.tensor([0])}


class Oracle(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images):
        return [{"boxes": torch.tensor([[0.0, 0.0, 4.0, 4.0]]), "scores": torch.tensor([1.0]), "labels": torch.tensor([0])} for _ in images]


def test_detection_map_scores_more_batches_than_the_open_file_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, hard))
    try:
        result = ue.metrics.detection_map(Oracle(), Windows(), batch_size=1, workers=2, device="cpu")
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert result["map"] == 1.0
