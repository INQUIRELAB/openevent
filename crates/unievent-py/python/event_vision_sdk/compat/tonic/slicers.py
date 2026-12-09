"""Slicers with the Tonic 1.7 protocol: ``get_slice_metadata``, ``slice_with_metadata`` and ``slice``."""
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "SliceAtIndices", "SliceAtTimePoints", "SliceByEventBins", "SliceByEventCount", "SliceByTime", "SliceByTimeBins",
    "Slicer", "slice_events_at_indices", "slice_events_at_timepoints", "slice_events_by_count",
    "slice_events_by_event_bins", "slice_events_by_time", "slice_events_by_time_bins",
]


@runtime_checkable
class Slicer(Protocol):
    def get_slice_metadata(self, data: Any, targets: Any) -> list: ...

    def slice_with_metadata(self, data: Any, targets: Any, metadata: Any) -> list: ...

    def slice(self, data: Any, targets: Any) -> list: ...


class _Ranges:
    def slice(self, data, targets):
        return self.slice_with_metadata(data, targets, self.get_slice_metadata(data, targets))

    @staticmethod
    def slice_with_metadata(data, targets, metadata):
        return [data[start:end] for start, end in metadata], targets


@dataclass(frozen=True)
class SliceByTime(_Ranges):
    time_window: float
    overlap: float = 0.0
    include_incomplete: bool = False
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    reset_time: bool = False

    def slice(self, data, targets):
        pieces, targets = self.slice_with_metadata(data, targets, self.get_slice_metadata(data, targets))
        if self.reset_time:
            pieces = [p.copy() for p in pieces]
            for i, piece in enumerate(pieces):
                piece["t"] = piece["t"] - i * self.time_window
        return pieces, targets

    def get_slice_metadata(self, data, targets):
        t = data["t"]
        stride = self.time_window - self.overlap
        assert stride > 0
        start = t[0] if self.start_time is None else self.start_time
        end = t[-1] if self.end_time is None else self.end_time
        span = (end - start - self.time_window) / stride
        n = max(int((np.ceil(span) if self.include_incomplete else np.floor(span)) + 1), 1)
        begins = np.arange(n) * stride + start
        lo = np.searchsorted(t, begins)[:n]
        hi = np.searchsorted(t, begins + self.time_window)[:n]
        return list(zip(lo, hi))


@dataclass(frozen=True)
class SliceByTimeBins(_Ranges):
    bin_count: int
    overlap: float = 0

    def get_slice_metadata(self, data, targets):
        assert "t" in data.dtype.names
        assert self.overlap < 1
        t = data["t"]
        window = (t[-1] - t[0]) // self.bin_count * (1 + self.overlap)
        begins = np.arange(self.bin_count) * (window * (1 - self.overlap)) + t[0]
        return list(zip(np.searchsorted(t, begins), np.searchsorted(t, begins + window)))


@dataclass(frozen=True)
class SliceByEventCount(_Ranges):
    event_count: int
    overlap: int = 0
    include_incomplete: bool = False

    def get_slice_metadata(self, data, targets):
        n_events = len(data)
        count = min(self.event_count, n_events)
        stride = self.event_count - self.overlap
        if stride <= 0:
            raise ValueError("Inferred stride <= 0")
        span = (n_events - count) / stride
        n = int((np.ceil(span) if self.include_incomplete else np.floor(span)) + 1)
        lo = (np.arange(n) * stride).astype(int)
        return list(zip(lo, lo + count))


@dataclass(frozen=True)
class SliceByEventBins(_Ranges):
    bin_count: int
    overlap: float = 0

    def get_slice_metadata(self, data, targets):
        count = int(len(data) // self.bin_count * (1 + self.overlap))
        lo = np.arange(self.bin_count) * int(count * (1 - self.overlap))
        return list(zip(lo, lo + count))


@dataclass
class SliceAtIndices(_Ranges):
    start_indices: np.ndarray
    end_indices: np.ndarray

    def get_slice_metadata(self, data, targets):
        return list(zip(self.start_indices, self.end_indices))


@dataclass
class SliceAtTimePoints(_Ranges):
    start_tw: np.ndarray
    end_tw: np.ndarray

    def get_slice_metadata(self, data, targets):
        t = data["t"]
        return list(zip(np.searchsorted(t, self.start_tw), np.searchsorted(t, self.end_tw)))


def slice_events_by_time(events, time_window, overlap=0, include_incomplete=False, start_time=None, end_time=None):
    return SliceByTime(time_window, overlap, include_incomplete, start_time, end_time).slice(events, None)[0]


def slice_events_by_time_bins(events, bin_count, overlap=0.0):
    return SliceByTimeBins(bin_count, overlap).slice(events, None)[0]


def slice_events_by_count(events, event_count, overlap=0, include_incomplete=False):
    return SliceByEventCount(event_count, overlap, include_incomplete).slice(events, None)[0]


def slice_events_by_event_bins(events, bin_count, overlap=0.0):
    return SliceByEventBins(bin_count, overlap).slice(events, None)[0]


def slice_events_at_indices(events, start_indices, end_indices):
    return SliceAtIndices(start_indices, end_indices).slice(events, None)[0]


def slice_events_at_timepoints(events, start_tw, end_tw):
    return SliceAtTimePoints(start_tw, end_tw).slice(events, None)[0]
