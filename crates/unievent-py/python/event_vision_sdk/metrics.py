try:
    import torch as _torch
except ImportError as error:
    raise ImportError("event_vision_sdk.metrics needs PyTorch, which is not installed. Install it with: pip install 'event-vision-sdk[train]' (on a machine without a GPU, first run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu)") from error

from .models import _default_workers

__all__ = ["accuracy", "detection_map"]


def _loader(dataset, batch_size, workers, collate_fn=None):
    workers = _default_workers() if workers is None else workers
    return _torch.utils.data.DataLoader(dataset, batch_size, shuffle=False, num_workers=workers, collate_fn=collate_fn)


def _device(model, device):
    if device is not None:
        return _torch.device(device)
    return next(model.parameters()).device


@_torch.no_grad()
def accuracy(model, dataset, *, batch_size=512, workers=None, device=None):
    device = _device(model, device)
    model.eval()
    right = seen = 0
    for x, y in _loader(dataset, batch_size, workers):
        right += int((model(x.to(device)).argmax(1).cpu() == y).sum())
        seen += len(y)
    return right / seen


@_torch.no_grad()
def detection_map(model, dataset, *, batch_size=32, workers=None, device=None, class_metrics=False):
    from torchmetrics.detection import MeanAveragePrecision
    from .torch import collate_detection
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=class_metrics, backend="pycocotools")
    want, seen = getattr(model, "input", None), getattr(dataset, "input", None)
    if want is not None and seen is not None:
        want.require(seen, reads_stream=hasattr(model, "predictions"),
                     context=f"the model was trained on {want} but this dataset builds {seen}; build it with input=model.input")
    if hasattr(model, "predictions"):
        for out, target in model.predictions(dataset):
            metric.update([{k: _torch.as_tensor(v) for k, v in out.items()}], [{k: _torch.as_tensor(v) for k, v in target.items()}])
    else:
        device = _device(model, device)
        model.eval()
        for x, targets in _loader(dataset, batch_size, workers, collate_detection):
            out = model([i.to(device) for i in x])
            metric.update([{k: v.cpu() for k, v in o.items()} for o in out], [{k: v.clone() for k, v in t.items()} for t in targets])
    result = metric.compute()
    return {k: (round(float(v), 4) if v.numel() == 1 else [round(float(a), 4) for a in v]) for k, v in result.items() if k != "classes" or class_metrics}
