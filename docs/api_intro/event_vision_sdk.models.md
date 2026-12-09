Standard torchvision networks adapted to event tensors, and one training loop. Pass the dataset's `in_channels` and
`num_classes` attributes rather than numbers: a `Detection` sample has 2 x `bins` channels (20 by default), an N-MNIST
count image has 2.

## `classifier(num_classes, in_channels, *, backbone="resnet18", pretrained=False, small=False)`

A torchvision ResNet whose first layer takes `in_channels` instead of 3 colour channels and whose last layer has
`num_classes` outputs. The input first passes a batch-norm layer, so raw event counts need no scaling.

| Parameter | Default | What it does |
|---|---|---|
| `num_classes` | required | number of outputs |
| `in_channels` | required | channels of one sample; use `dataset.in_channels` |
| `backbone` | `"resnet18"` | any torchvision ResNet name: `resnet18`, `resnet34`, `resnet50`, ... |
| `pretrained` | `False` | start from torchvision's ImageNet weights (downloaded once, see below). The first layer's colour weights are averaged and spread over `in_channels` |
| `small` | `False` | for inputs of a few dozen pixels such as N-MNIST's 34 x 34: replaces the 7 x 7 stride-2 first layer and the max-pool with one 3 x 3 stride-1 layer, so the image is not shrunk 4 times before the first block |

## `detector(num_classes, in_channels, *, backbone="resnet34", pretrained=True, score_thresh=0.05, **kwargs)`

A torchvision FCOS detector on a ResNet with a feature pyramid. It does not resize or colour-normalise its input:
event tensors go in at their own size, padded to a multiple of 32.

| Parameter | Default | What it does |
|---|---|---|
| `num_classes` | required | number of object classes; use `train.num_classes` |
| `in_channels` | required | channels of one sample; use `train.in_channels` |
| `backbone` | `"resnet34"` | torchvision ResNet name |
| `pretrained` | `True` | start the backbone from ImageNet weights. The quickstart's eTraM numbers use them. `pretrained=False` starts from random weights and downloads nothing |
| `score_thresh` | `0.05` | boxes scoring below this are not returned |
| `**kwargs` | | passed to torchvision's `FCOS`, for example `detections_per_img=100` or `nms_thresh=0.6` |

**Weight download.** With `pretrained=True` the first call downloads the backbone's ImageNet weights from
`download.pytorch.org` into PyTorch's cache (`~/.cache/torch/hub/checkpoints`, or `$TORCH_HOME/hub/checkpoints`) and
reuses them after that: 87,319,819 bytes for `resnet34`, 46,830,571 bytes for `resnet18` (file sizes in that
folder). A machine without internet access needs `pretrained=False` or the file copied there.

## `fit(model, dataset, *, epochs=10, batch_size=32, lr=1e-3, weight_decay=1e-4, workers=None, device=None, amp=True, clip=10.0, log=None)`

Trains `model` on `dataset` and returns it in evaluation mode. It sees whether the task is detection (the sample's
target is a dictionary) or classification (an integer label) and picks the loss to match.

| Parameter | Default | What it does |
|---|---|---|
| `epochs` | `10` | passes over the dataset |
| `batch_size` | `32` | samples per step. The last short batch is dropped when the dataset is larger than one batch |
| `lr` | `1e-3` | peak learning rate. It rises over the first 10% of steps and then falls to near zero (one-cycle schedule) |
| `weight_decay` | `1e-4` | AdamW weight decay |
| `workers` | `None` | DataLoader worker processes. `None` means the number of CPU cores this process may use (its CPU affinity where the system reports one), at most 8. `0` loads in the main process |
| `device` | `None` | `"cuda"` when PyTorch sees a GPU, else `"cpu"`. Pass `"cpu"` or `"cuda:1"` to choose |
| `amp` | `True` | bfloat16 mixed precision on a GPU; has no effect on the CPU |
| `clip` | `10.0` | gradient-norm clipping |
| `log` | `None` | function that receives each progress line; `None` prints to standard error |

Before the first epoch it prints one line saying where it trains, for example
`fit: 60000 samples on cpu (cpu), 8 loader workers, amp=False` (N-MNIST on a machine without a GPU), then one line per epoch with the mean
loss and the elapsed seconds. On a CPU, training the detector is slow: check that line when you expected a GPU. A
GPU needs the CUDA build of PyTorch (see [Install](../../quickstart.md#1-install)).
