import os
from typing import Any, Iterator, Literal, Optional, Union

from . import receipt as receipt
from ._native import _TimeBase

_PathLike = Union[str, os.PathLike[str]]

def seal(path: _PathLike, window_us: int = 50000, out: Optional[_PathLike] = None) -> str: ...

class Certificate:
    mode: Literal["seal", "ledger"]
    window_us: int
    t0: int
    file_identical: Optional[bool]
    state: Optional[str]
    time_base: _TimeBase
    metadata_changed: list[str]
    verdicts: list[dict[str, Any]]
    def __init__(self, data: dict[str, Any]) -> None: ...
    def kept(self) -> list[dict[str, Any]]: ...
    def verdict_at(self, t_us: int) -> str: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[dict[str, Any]]: ...
    def __getitem__(self, i: int) -> dict[str, Any]: ...

def certify(path: _PathLike, seal: Optional[Union[_PathLike, dict[str, Any]]] = None, window_us: Optional[int] = None, time_base: _TimeBase = "first") -> Certificate: ...

__all__ = ["Certificate", "certify", "receipt", "seal"]
