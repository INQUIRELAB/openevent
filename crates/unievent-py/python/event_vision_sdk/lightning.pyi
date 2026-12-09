from __future__ import annotations
import os
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union
from torch.utils.data import DataLoader, Dataset
from ._native import Events

_Path = Union[str, bytes, os.PathLike[str], os.PathLike[bytes]]
_Split = Union[None, _Path, Iterable[_Path], Dataset[Any]]

class EventDataModule:
    batch_size: int
    num_workers: int
    collate_fn: Callable[[Sequence[Any]], Any]
    shuffle: bool
    persistent_workers: bool
    pin_memory: bool
    loader_kwargs: dict[str, Any]
    datasets: dict[str, Dataset[Any]]
    def __init__(self, train: _Split = None, val: _Split = None, test: _Split = None, predict: _Split = None, *,
                 batch_size: int = 1, num_workers: int = 0, collate_fn: Callable[[Sequence[Any]], Any] = ...,
                 shuffle: bool = True, persistent_workers: Optional[bool] = None, pin_memory: bool = False,
                 window_us: Optional[int] = None, n_events: Optional[int] = None,
                 transform: Optional[Callable[[Events], Any]] = None, dataset_kwargs: Optional[Mapping[str, Any]] = None,
                 **loader_kwargs: Any) -> None: ...
    def setup(self, stage: Optional[str] = None) -> None: ...
    def train_dataloader(self) -> DataLoader[Any]: ...
    def val_dataloader(self) -> DataLoader[Any]: ...
    def test_dataloader(self) -> DataLoader[Any]: ...
    def predict_dataloader(self) -> DataLoader[Any]: ...
