"""Live capture from a GenX320, and replay of a recording through the same session (type stubs)."""
from types import TracebackType
from typing import Literal, Optional, Type, final


from ._native import EventStream, _Layout, Ledger, _PathLike

__all__ = ["Camera", "available", "replay"]
_Policy = Literal["required", "required_gap", "drop_oldest", "drop_newest"]

@final
class Camera:
    def __new__(
        cls,
        dev: str = "/dev/video0",
        *,
        nbuf: int = 32,
        record: Optional[_PathLike] = None,
        layout: _Layout = "aos",
        i2c: Optional[str] = "auto",
        heap: Optional[str] = None,
        csi2_regs: None = None,
        policy: _Policy = "required",
        credits: int = 1000,
    ) -> Camera: ...
    def stream(
        self,
        *,
        delta_t: Optional[int] = None,
        n_events: Optional[int] = None,
        start_ts: Optional[int] = None,
        skip_empty: bool = True,
        max_gap_windows: int = 1000000,
        max_pending_events: int = 8000000,
    ) -> EventStream: ...
    def configure(self, facility: str, value: bytes) -> None: ...
    def stop(self) -> Ledger: ...
    def ledger(self) -> Ledger: ...
    def health(self) -> dict[str, str]: ...
    @property
    def frames(self) -> int: ...
    @property
    def clean(self) -> bool: ...
    @property
    def ledger_clean(self) -> bool: ...
    @property
    def done(self) -> bool: ...
    def __enter__(self) -> Camera: ...
    def __exit__(self, exc_type: Optional[Type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]) -> bool: ...

def replay(
    path: _PathLike,
    *,
    layout: _Layout = "aos",
    speed: float = 1.0,
    lose_frame: Optional[int] = None,
    max_words: int = 4096,
    record: Optional[_PathLike] = None,
    policy: _Policy = "required",
    credits: int = 1000,
    backpressure: bool = True,
    pacing: Literal["events", "frames"] = "events",
) -> Camera: ...
def available(dev: str = "/dev/video0") -> bool: ...
def usb_preflight(relaunch: bool = False) -> str: ...
