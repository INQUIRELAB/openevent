"""event_vision_sdk: an event-camera SDK for Python (type stubs)."""
from typing import Any, Iterator, Literal, Optional, Union, overload

import numpy as np
import numpy.typing as npt

from . import archive as archive
from . import cert as cert
from . import datasets as datasets
from . import evidence as evidence
from . import input as input
from . import live as live
from . import metrics as metrics
from . import models as models
from .models import pretrained as pretrained
from . import ops as ops
from . import repr as repr
from . import rvt as rvt
from . import serve as serve
from . import stream as stream
from . import theory as theory
from . import torch as torch
from . import transforms as transforms
from ._native import (
    EVENT_DTYPE as EVENT_DTYPE,
    Events as Events,
    EventStream as EventStream,
    EventWindows as EventWindows,
    Filter as Filter,
    _Geometry,
    _Layout,
    Ledger as Ledger,
    _PathLike,
    ReadError as ReadError,
    WriteError as WriteError,
    Recording as Recording,
    SparseTensor as SparseTensor,
    _TimeBase,
    __version__ as __version__,
    decode as decode,
    encode as encode,
    formats as formats,
    register_format as register_format,
    represent as represent,
    write as write,
    write_dat as write_dat,
    write_raw as write_raw,
)
from . import receipt as receipt

@overload
def read(
    path: _PathLike,
    *,
    layout: _Layout = "aos",
    prefetch: int = 0,
    out: None = None,
    format: Optional[str] = None,
    stream: Optional[str] = None,
    time_base: _TimeBase = "first",
    chunk_bytes: int = 262144,
    archive_mode: Literal["strict", "point_in_time", "verify_streaming", "salvage"] = "point_in_time",
    geometry: Optional[_Geometry] = None,
    columns: Optional[str] = None,
    chip: Optional[str] = None,
    convention: Optional[Literal["jaer", "raw"]] = None,
    time_unit: Optional[str] = None,
    timestamp_unit: Optional[Literal["us", "ns"]] = None,
    drop_columns: Optional[list[str]] = None,
    archive_cache_bytes: int = 134217728,
    strict_geometry: bool = False,
) -> Events: ...
@overload
def read(
    path: _PathLike,
    *,
    layout: Literal["aos"] = "aos",
    prefetch: int = 0,
    out: npt.NDArray[np.void],
    format: Optional[str] = None,
    stream: Optional[str] = None,
    time_base: _TimeBase = "first",
    chunk_bytes: int = 262144,
    archive_mode: Literal["strict", "point_in_time", "verify_streaming", "salvage"] = "point_in_time",
    geometry: Optional[_Geometry] = None,
    columns: Optional[str] = None,
    chip: Optional[str] = None,
    convention: Optional[Literal["jaer", "raw"]] = None,
    time_unit: Optional[str] = None,
    timestamp_unit: Optional[Literal["us", "ns"]] = None,
    drop_columns: Optional[list[str]] = None,
    archive_cache_bytes: int = 134217728,
    strict_geometry: bool = False,
) -> npt.NDArray[np.void]: ...

class Source:
    @property
    def is_live(self) -> bool: ...
    @property
    def duration(self) -> Optional[int]: ...
    def stream(self, **kwargs: Any) -> EventStream: ...

def sources() -> list[dict[str, Any]]: ...
def sample_evt3_path() -> Any: ...
def diagnose(path: str, **kwargs: Any) -> Any: ...
def open(source: _PathLike, **kwargs: Any) -> Any: ...
def to_frames(
    x: Any,
    *,
    fps: float = 30,
    window: Optional[int] = None,
    polarity_colors: Optional[tuple[str, str]] = None,
    theme: str = "okabe",
    polarity: Literal["both", "on", "off"] = "both",
    afterglow: bool = True,
    max_frames: Optional[int] = None,
    geometry: Optional[tuple[int, int]] = None,
    times: bool = False,
) -> Any: ...
def show(
    x: Any,
    *,
    window: Optional[int] = None,
    fps: float = 30,
    polarity_colors: Optional[tuple[str, str]] = None,
    theme: str = "okabe",
    polarity: Literal["both", "on", "off"] = "both",
    afterglow: bool = True,
    max_frames: Optional[int] = None,
    geometry: Optional[tuple[int, int]] = None,
    backend: Literal["auto", "notebook", "opencv", "terminal", "png"] = "auto",
    out_dir: Optional[str] = None,
    scale: int = 2,
) -> Any: ...

class Arena:
    def __init__(self, events: int = 0) -> None: ...
    @property
    def capacity(self) -> int: ...
    def read(self, source: Any, **open_kwargs: Any) -> npt.NDArray[np.void]: ...

__all__ = [
    "__version__", "archive", "Arena", "cert", "decode", "diagnose", "encode", "EVENT_DTYPE", "Events", "EventStream", "evidence", "Filter", "formats", "input", "Ledger", "live", "open", "ops", "read", "ReadError", "Recording", "register_format", "repr", "represent", "show", "simulate", "Source", "sources", "SparseTensor", "to_frames", "write", "write_dat", "write_raw", "WriteError",
]

def simulate(source: _PathLike, out: _PathLike, *, credits: int = ..., **params: Any) -> dict[str, Any]: ...
