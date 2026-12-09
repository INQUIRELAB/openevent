from __future__ import annotations
import os
from typing import Any, Iterator, Optional, Union
import numpy as np
from ._native import Recording

class EventsIterator:
    start_ts: int
    mode: str
    delta_t: int
    n_events: int
    max_duration: Optional[int]
    end_ts: Optional[int]
    relative_timestamps: bool
    copy: bool
    reader: Recording
    current_time: int
    def __init__(self, input_path: Union[str, os.PathLike[str]], start_ts: int = 0, mode: str = "delta_t", delta_t: int = 10000, n_events: int = 10000, max_duration: Optional[int] = None, relative_timestamps: bool = False, *, copy: bool = True, do_time_shifting: bool = True, **kwargs: Any) -> None: ...
    def get_size(self) -> tuple[Optional[int], Optional[int]]: ...
    def get_current_time(self) -> int: ...
    def get_ext_trigger_events(self) -> np.ndarray: ...
    def __iter__(self) -> Iterator[np.ndarray]: ...
