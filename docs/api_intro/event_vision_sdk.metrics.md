Scores for a trained model on a held-out dataset. Both functions put the model in evaluation mode, run it without
gradients on the device its weights are on (or `device=`), and read the dataset in order.

## `accuracy(model, dataset, *, batch_size=512, workers=None, device=None)`

The fraction of samples whose highest-scoring class is the label, from 0 to 1. `0.9914` means 99.14% correct.

## `detection_map(model, dataset, *, batch_size=32, workers=None, device=None, class_metrics=False)`

COCO mean average precision of the detector's boxes against the dataset's boxes, computed by torchmetrics with the
`pycocotools` backend. It returns a dictionary of 14 numbers:

| Key | Meaning |
|---|---|
| `map` | **the headline mAP**: precision averaged over box-overlap thresholds 0.50, 0.55, ..., 0.95 and over classes. This is the number papers call mAP or COCO mAP |
| `map_50` | the same at overlap 0.50 only (often written mAP50 or AP50) |
| `map_75` | the same at overlap 0.75 only |
| `map_small`, `map_medium`, `map_large` | `map` over objects under 32 x 32 pixels, between 32 x 32 and 96 x 96, and over 96 x 96, measured in the dataset's pixels (after `downsample`) |
| `mar_1`, `mar_10`, `mar_100` | mean recall when the model may return at most 1, 10 or 100 boxes per window |
| `mar_small`, `mar_medium`, `mar_large` | `mar_100` by object size, as above |
| `map_per_class`, `mar_100_per_class` | per-class lists when `class_metrics=True`, with an extra `classes` key giving the class of each entry |

**`-1` means "no data", not a score.** A size bucket with no ground-truth boxes in the dataset reads `-1` (for example
no object over 96 x 96 pixels), and the two per-class keys read `-1` unless
`class_metrics=True`. A real score is between 0 and 1.

| Parameter | Default | What it does |
|---|---|---|
| `batch_size` | `32` (`512` for `accuracy`) | samples per forward pass; lower it if the GPU runs out of memory |
| `workers` | `None` | DataLoader worker processes; `None` means the number of CPU cores this process may use (its CPU affinity where the system reports one), at most 8 |
| `device` | `None` | the device the model's weights are on |
| `class_metrics` | `False` | also return per-class lists (slower) |

Evaluate on a dataset built with the same `bins`, `downsample` and `num_classes` as the training set, and with
`split="val"` so its boxes are not filtered as training boxes are.
