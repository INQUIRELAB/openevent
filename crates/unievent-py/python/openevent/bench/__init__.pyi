from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from .nonvision_stream import NONVISION_RECIPE as NONVISION_RECIPE
from .nonvision_stream import nonvision_eval_streams as nonvision_eval_streams
from .nonvision_stream import nonvision_stream as nonvision_stream
from .nonvision_stream import nonvision_training_batch as nonvision_training_batch
from .nonvision_stream import preregistered_fill as preregistered_fill

__all__ = ["APInterval", "BenchError", "ClockProfile", "Completion", "NONVISION_RECIPE", "Service", "Window", "certified_order", "evaluate", "hold",
           "interval_iou", "kendall_tau_b", "load_clock", "main", "markdown", "nonvision_eval_streams", "nonvision_stream", "nonvision_training_batch",
           "pair_gap", "parse_ms", "preregistered_fill", "queries", "read_cache", "replay", "run", "summarize"]


class BenchError(ValueError): ...


@dataclass(frozen=True)
class Service:
    ms: float
    tag: str
    clipped: int = ...


@dataclass(frozen=True)
class Window:
    camera: int
    seq: int
    close_us: int
    release_us: int
    events: int = ...
    wall_ms: Optional[float] = ...


@dataclass(frozen=True)
class Completion:
    camera: int
    seq: int
    close_us: int
    start_us: int
    finish_us: int
    batch: int
    service_ms: float
    clipped: int = ...


@dataclass(frozen=True)
class APInterval:
    lo: float
    pt: float
    hi: float
    certifiable: bool
    envelope_kind: str
    images: int
    gt: int
    unsupported_queries: int = ...
    @property
    def width(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...


class ClockProfile:
    name: str
    data: dict[str, Any]
    digest: str
    def check(self, card: Any, batch: int, quantile: str) -> Optional[Service]: ...
    def service(self, card: Any, q: int, quantile: str, events: Optional[int], window_us: Optional[int], wall_ms: Optional[float] = ...,
                probe: bool = ...) -> Optional[Service]: ...


def load_clock(spec: str, calibration: Optional[Mapping[str, Any]] = ...) -> ClockProfile: ...
def replay(windows: Iterable[Window], service: Callable[[Sequence[Window]], Service], q: int = ...) -> list[Completion]: ...
def hold(completions: Iterable[Completion], camera: int, query_us: int) -> Optional[Completion]: ...
def parse_ms(text: str, name: str) -> int: ...
def queries(lab: np.ndarray, filt: Optional[Mapping[str, int]], phase_us: int = ..., cadence_us: Optional[int] = ...,
            envelope: Optional[Mapping[str, Any]] = ...) -> tuple[list[dict[str, Any]], int, int]: ...
def read_cache(path: str, cards_by_name: dict[str, Any], dataset: str, split: str, man_sha: Optional[str]) -> tuple[dict[Any, Any], str]: ...
def markdown(doc: Mapping[str, Any]) -> str: ...
def evaluate(images: Sequence[Mapping[str, Any]], classes: Sequence[int], iou_thrs: np.ndarray = ..., max_dets: int = ...
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
def summarize(images: Sequence[Mapping[str, Any]], classes: Sequence[int], iou_thrs: np.ndarray = ..., envelope_kind: str = ...,
              certifiable: Optional[bool] = ..., unsupported: int = ...) -> APInterval: ...
def interval_iou(dt_xywh: np.ndarray, env: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]: ...
def kendall_tau_b(a: Sequence[float], b: Sequence[float]) -> Optional[float]: ...
def pair_gap(a: APInterval, b: APInterval) -> list[float]: ...
def certified_order(a: APInterval, b: APInterval, same_protocol: bool = ...) -> Optional[int]: ...
def run(argv: Optional[Sequence[str]] = ..., prog: str = ...) -> int: ...
def main(argv: Optional[Sequence[str]] = ..., prog: str = ...) -> int: ...
