import os
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, Union

import numpy as np
import numpy.typing as npt
from torch import Tensor
from torch.utils.data import Dataset

from ._native import Events
from .input import Input, register as register
from .repr import Representation

__all__ = ["Detection", "DatasetUnavailable", "NMNIST", "collate", "fetch", "fetch_all", "load", "names", "profile", "profiles", "read_options", "register"]

_Path = Union[str, os.PathLike[str]]

def names() -> list[str]: ...
def read_options(dataset: str) -> dict[str, Any]: ...
def fetch(dataset: str, split: str = "test", root: str | os.PathLike[str] | None = None, *, download: bool = False, unpack: bool = False) -> dict[str, Any]: ...
def fetch_all(dataset: str, split: str = "test", root: str | os.PathLike[str] | None = None, *, download: bool = False, limit: int | None = None) -> list[dict[str, Any]]: ...
def profiles() -> dict[str, list[str]]: ...
def profile(name: str, version: str = "v1") -> dict[str, Any]: ...
def load(name: str, split: str = "train", *, profile: str = "v1", representation: Any = None, root: Optional[_Path] = None, download: bool = False,
         cache: Optional[_Path] = None, **overrides: Any) -> Dataset[tuple[Any, Any]]: ...
def collate(batch: Sequence[tuple[Any, Any]]) -> tuple[Any, Any]: ...

class DatasetUnavailable(LookupError): ...

class NMNIST(Dataset[tuple[Tensor, int]]):
    geometry: tuple[int, int]
    num_classes: int
    in_channels: int
    zip: str
    split: str
    files: list[str]
    labels: npt.NDArray[np.int64]
    tensors: Optional[npt.NDArray[np.float32]]
    transform: Optional[Callable[[Events], Any]]
    def __init__(self, root: Optional[_Path] = None, split: str = "train", download: bool = False, representation: Union[str, Representation, None] = None, *,
                 transform: Optional[Callable[[Events], Any]] = None, cache: Optional[_Path] = None, **params: Any) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> tuple[Any, int]: ...

class Detection(Dataset[tuple[Tensor, dict[str, Tensor]]]):
    root: Optional[str]
    layout: str
    split: str
    recordings: list[str]
    skipped: list[str]
    num_classes: int
    in_channels: int
    geometry: tuple[int, int]
    cache: Optional[str]
    shuffle: bool
    shuffle_buffer: int
    def __iter__(self) -> Iterator[tuple[Tensor, dict[str, Tensor]]]: ...
    def windows(self, input: Any = None) -> Iterator[Any]: ...
    def __init__(self, root: Optional[_Path] = None, *, split: str = "train", window_us: Optional[int] = None, bins: Optional[int] = None, preset: Optional[str] = None, downsample: Optional[int] = None, every: int = 1,
                 filter: Optional[str] = "rvt", num_classes: Optional[int] = None, cache: Union[bool, _Path, None] = None, open_kwargs: Optional[Mapping[str, Any]] = None,
                 pairs: Optional[Sequence[tuple[_Path, _Path]]] = None, layout: Optional[str] = None, shuffle: Optional[bool] = None, shuffle_buffer: int = 64, input: Optional[Input] = None, geometry: Optional[Sequence[int]] = None) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]: ...
