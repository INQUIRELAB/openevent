"""The MCAP + XDC1 archive: write, inspect (type stubs)."""
from typing import Any, Literal, Optional

__all__ = ["inspect", "write"]

from ._native import _EventsLike, _Geometry, _PathLike

def write(
    path: _PathLike,
    source: Any,
    *,
    packet_bytes: int = 65536,
    zstd_level: int = 3,
    recording_id: Optional[bytes] = None,
    sensor: Optional[str] = None,
    geometry: Optional[_Geometry] = None,
    sync: Literal["chunk", "close"] = "chunk",
    chunk_bytes: int = 4194304,
) -> dict[str, Any]: ...
def inspect(path: _PathLike, mode: Literal["strict", "point_in_time", "verify_streaming", "salvage"] = "point_in_time") -> dict[str, Any]: ...
from ._native import xdc1_decode as xdc1_decode, xdc1_encode as xdc1_encode
