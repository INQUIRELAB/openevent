from typing import Any, Optional, Sequence, Union
import torch
from torch import nn

__all__ = ["accuracy", "detection_map"]

def accuracy(model: nn.Module, dataset: Sequence[Any], *, batch_size: int = 512, workers: Optional[int] = None, device: Union[str, torch.device, None] = None) -> float: ...
def detection_map(model: nn.Module, dataset: Sequence[Any], *, batch_size: int = 32, workers: Optional[int] = None, device: Union[str, torch.device, None] = None,
                  class_metrics: bool = False) -> dict[str, Union[float, list[float]]]: ...
