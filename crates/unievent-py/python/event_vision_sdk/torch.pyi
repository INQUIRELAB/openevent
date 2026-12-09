"""PyTorch windows and streaming datasets (requires event-vision-sdk[torch])."""
from __future__ import annotations
import os
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Optional, Sequence, Union
from torch.utils.data import DataLoader as _TorchDataLoader, Dataset, IterableDataset
from ._native import Events

_Path = Union[str, bytes, os.PathLike[str], os.PathLike[bytes]]
_Files = Union[_Path, Iterable[_Path]]
_Transform = Callable[[Events], Any]

def take(events: Events) -> dict[str, Any]: ...
def collate(batch: Sequence[Any], *, packed: bool = False, pad_value: int = 0) -> Any: ...
def collate_packed(batch: Sequence[Any]) -> Any: ...
def collate_detection(batch: Sequence[tuple[Any, dict[str, Any]]]) -> tuple[list[Any], list[dict[str, Any]]]: ...

class DataLoader(_TorchDataLoader[Any]):
    def __init__(self, dataset: Any, *args: Any, shared_memory_mb: int = 512, copy: bool = False, worker_init_fn: Optional[Callable[[int], None]] = None, **kwargs: Any) -> None: ...

class EventDataset(Dataset[dict[str, Any]]):
    files: tuple[str, ...]
    window_us: Optional[int]
    n_events: Optional[int]
    transform: Optional[_Transform]
    read_events: int
    max_window_events: int
    open_kwargs: dict[str, Any]
    file_ledgers: dict[int, str]
    cache_events: int
    def __init__(self, files: _Files, *, window_us: Optional[int] = None, n_events: Optional[int] = None, transform: Optional[_Transform] = None, read_events: int = 65536, max_window_events: int = 8000000, open_kwargs: Optional[Mapping[str, Any]] = None, cache_events: int = 50000000, receipt: Union[None, bool, str] = None) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> dict[str, Any]: ...
    def close(self) -> None: ...

class IterableEventDataset(IterableDataset[dict[str, Any]]):
    files: tuple[str, ...]
    window_us: Optional[int]
    n_events: Optional[int]
    transform: Optional[_Transform]
    read_events: int
    max_window_events: int
    open_kwargs: dict[str, Any]
    file_ledgers: dict[int, str]
    def __init__(self, files: _Files, *, window_us: Optional[int] = None, n_events: Optional[int] = None, transform: Optional[_Transform] = None, read_events: int = 65536, max_window_events: int = 8000000, open_kwargs: Optional[Mapping[str, Any]] = None, receipt: Union[None, bool, str] = None) -> None: ...
    def __iter__(self) -> Iterator[dict[str, Any]]: ...

class FileDataset(Dataset[dict[str, Any]]):
    files: tuple[str, ...]
    labels: Optional[list[Any]]
    classes: Optional[tuple[str, ...]]
    representation: Optional[str]
    params: dict[str, Any]
    fused: bool
    arena: bool
    open_kwargs: dict[str, Any]
    transform: Optional[_Transform]
    def __init__(self, files: _Files, *, representation: Optional[str] = None, params: Optional[Mapping[str, Any]] = None, labels: Union[None, Iterable[Any], Literal["folder"]] = None, fused: bool = True, arena: bool = False, open_kwargs: Optional[Mapping[str, Any]] = None, receipt: Union[None, bool, str] = None, transform: Optional[_Transform] = None) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> dict[str, Any]: ...

def pad_collate(batch: Sequence[Any], *, batch_first: bool = True, pad_value: float = 0) -> Any: ...

class AnytimeRawDataset(IterableDataset[dict[str, Any]]):
    files: list[str]
    def __init__(self, files: _Files, *, window_us_range: tuple[int, int] = (10_000, 150_000), sampling: Literal["log_uniform", "uniform"] = "log_uniform", random_phase: bool = True, dt_us_range: tuple[int, int] = (10_000, 150_000), bins: int = 10, counter_mode: Literal["saturate", "wrap_mod_256"] = "saturate", cutoff: int = 10, labels_fn: Optional[Any] = None, bbox_npy: Any = None, device: Any = None, dtype: Any = None, seed: int = 0, open_kwargs: Optional[Mapping[str, Any]] = None) -> None: ...
    def set_epoch(self, epoch: int) -> None: ...
    def __iter__(self) -> Iterator[dict[str, Any]]: ...
