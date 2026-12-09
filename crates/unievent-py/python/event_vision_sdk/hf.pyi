from __future__ import annotations
import os
from typing import Any, Optional, Union
import datasets
from ._native import Events

_Source = Union[Events, str, bytes, os.PathLike[str], os.PathLike[bytes], Any]

def to_dataset(source: _Source, *, window_us: Optional[int] = None, n_events: Optional[int] = None) -> datasets.Dataset: ...
def from_dataset(dataset: datasets.Dataset, geometry: Optional[tuple[int, int]] = None, time_unit: Optional[str] = None) -> Events: ...
def window(dataset: datasets.Dataset, index: int, geometry: Optional[tuple[int, int]] = None, time_unit: Optional[str] = None) -> Events: ...
