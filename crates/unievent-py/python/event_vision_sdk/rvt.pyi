from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import os
import numpy as np
import numpy.typing as npt
import torch

__all__ = ["RVT", "RVT_COMMIT", "RVT_REPOSITORY", "CHECKPOINTS", "CLASSES"]

RVT_REPOSITORY: str
RVT_COMMIT: str
CHECKPOINTS: Dict[Tuple[str, str], str]
CLASSES: Dict[str, Tuple[str, ...]]

class RVT:
    dataset: str
    variant: str
    preset: str
    dt_us: int
    classes: Tuple[str, ...]
    geometry: Tuple[int, int]
    downsample: int
    bins: int
    score_thresh: float
    nms_thresh: float
    device: torch.device
    half: bool
    model: torch.nn.Module
    def __init__(self, checkpoint: Union[str, os.PathLike[str], None] = None, *, variant: str = "base", dataset: str = "gen1",
                 rvt_root: Union[str, os.PathLike[str], None] = None, device: Union[str, torch.device, None] = None, half: Optional[bool] = None,
                 score_thresh: float = 0.1, nms_thresh: Optional[float] = None, preset: Optional[str] = None, dt_us: Optional[int] = None, labels: Any = None, input: Any = None,
                 geometry: Optional[Sequence[int]] = None, classes: Optional[Sequence[str]] = None) -> None: ...
    def reset(self) -> None: ...
    def step(self, windows: npt.ArrayLike, detect: Union[bool, Sequence[bool]] = True) -> List[Optional[Dict[str, np.ndarray]]]: ...
    def __call__(self, source: Any, *, ends: Optional[npt.ArrayLike] = None, at: Optional[npt.ArrayLike] = None, origin: Optional[int] = None,
                 open_kwargs: Optional[Mapping[str, Any]] = None) -> Union[List[Dict[str, Any]], Dict[Any, List[Dict[str, Any]]]]: ...
    def predictions(self, stream: Any) -> Iterator[Tuple[Dict[str, Any], Mapping[str, Any]]]: ...
