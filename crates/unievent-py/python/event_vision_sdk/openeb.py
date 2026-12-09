import os

import numpy as np

import event_vision_sdk as _ue
from ._native import EVENT_DTYPE

__all__ = ["EventsIterator"]

_CHUNK = 1 << 16
_BATCH = 1 << 16


def _empty():
    return np.empty((0,), dtype=EVENT_DTYPE)


def _chunks(stream, start_ts):
    for chunk in stream:
        chunk = np.ascontiguousarray(chunk, dtype=EVENT_DTYPE)
        if not len(chunk):
            continue
        t = np.ascontiguousarray(chunk["t"])
        lo = 0
        if t[0] < start_ts:
            lo = int(np.searchsorted(t, start_ts, side="left"))
            if lo == len(t):
                continue
        yield chunk.view(np.uint64), t, lo


def _join(parts, copy):
    if not parts:
        return _empty()
    if len(parts) == 1:
        raw = parts[0].copy() if copy else parts[0]
    else:
        raw = np.concatenate(parts)
    return raw.view(EVENT_DTYPE)


class EventsIterator:
    def __init__(self, input_path, start_ts=0, mode="delta_t", delta_t=10000, n_events=10000,
                 max_duration=None, relative_timestamps=False, *, copy=True, do_time_shifting=True, **kwargs):
        if mode in ("delta_t", "mixed") and start_ts % delta_t != 0:
            raise ValueError(f"start_ts ({start_ts}) must be a multiple of delta_t ({delta_t})")
        if mode == "n_events" and start_ts > 0:
            raise ValueError("start_ts must be 0 when loading n_events")
        if mode not in ("delta_t", "n_events", "mixed"):
            raise ValueError(f"mode must be 'delta_t', 'n_events' or 'mixed', not {mode!r}")
        if (mode != "n_events" and delta_t <= 0) or (mode != "delta_t" and n_events <= 0):
            raise ValueError("delta_t and n_events must be positive for the mode that uses them")
        self.start_ts = int(start_ts)
        self.mode = mode
        self.delta_t = 0 if mode == "n_events" else int(delta_t)
        self.n_events = 0 if mode == "delta_t" else int(n_events)
        self.max_duration = max_duration
        self.end_ts = None if max_duration is None else int(max_duration) + self.start_ts
        self.relative_timestamps = relative_timestamps
        self.copy = copy
        if not do_time_shifting:
            kwargs.setdefault("time_base", "absolute")
        self.reader = _ue.open(os.fspath(input_path), **kwargs)
        self.current_time = 0
        self._ran = False

    def get_size(self):
        geometry = self.reader.geometry
        return (None, None) if geometry is None else (geometry[1], geometry[0])

    def get_current_time(self):
        return self.current_time

    def get_ext_trigger_events(self):
        raise RuntimeError("this reader does not handle ext_trigger events (EventsIterator from event_vision_sdk.openeb)")

    def __repr__(self):
        return (f"EventsIterator({self.reader.path})\ndelta_t {self.delta_t} us\n"
                f"starts_ts {self.start_ts} us end_ts {self.end_ts}")

    def _out(self, parts, prev):
        events = _join(parts, self.copy)
        if self.end_ts is not None and events.size and events["t"][-1] >= self.end_ts:
            events = events[events["t"] < self.end_ts]
        if self.relative_timestamps and events.size:
            if not events.flags.writeable:
                events = events.copy()
            events["t"] -= int(prev)
        return events

    def __iter__(self):
        if self._ran:
            raise Exception("Can not iterate twice over the same EventIterator!")
        self._ran = True
        with self.reader.stream(n_events=_CHUNK) as stream:
            yield from getattr(self, "_" + self.mode)(_chunks(stream, self.start_ts if self.mode != "n_events" else 0))

    def _delta_t(self, chunks):
        dt, end = self.delta_t, self.end_ts
        prev = self.current_time = self.start_ts
        if end is not None and prev >= end:
            return
        pending = []
        for raw, t, lo in chunks:
            last = int(t[-1])
            while last - prev >= dt:
                k = min((last - prev) // dt, _BATCH)
                if end is not None:
                    k = min(k, -(-(end - prev) // dt))
                cuts = np.searchsorted(t, prev + dt * np.arange(1, k + 1, dtype=np.int64), side="left").tolist()
                for cut in cuts:
                    if cut > lo:
                        pending.append(raw[2 * lo:2 * cut])
                    self.current_time = prev + dt
                    yield self._out(pending, prev)
                    pending, prev, lo = [], prev + dt, max(lo, cut)
                    if end is not None and prev >= end:
                        return
            pending.append(raw[2 * lo:])
        if pending:
            self.current_time = prev + dt
            yield self._out(pending, prev)

    def _n_events(self, chunks):
        n, end = self.n_events, self.end_ts
        prev = 0
        pending, have = [], 0
        for raw, t, lo in chunks:
            m = len(t)
            while m - lo >= n - have:
                if end is not None and prev >= end:
                    return
                cut = lo + n - have
                pending.append(raw[2 * lo:2 * cut])
                prev, self.current_time = self.current_time, int(t[cut - 1])
                events = self._out(pending, prev)
                pending, have, lo = [], 0, cut
                if not events.size and end is not None and prev >= end:
                    return
                yield events
            if lo < m:
                pending.append(raw[2 * lo:])
                have += m - lo
        if pending and not (end is not None and prev >= end):
            prev, self.current_time = self.current_time, int(pending[-1][-2:].view(EVENT_DTYPE)["t"][0])
            events = self._out(pending, prev)
            if events.size or end is None or prev < end:
                yield events

    def _mixed(self, chunks):
        n, dt, end = self.n_events, self.delta_t, self.end_ts
        self.current_time = self.start_ts
        pending, have = [], 0
        for raw, t, lo in chunks:
            m = len(t)
            while lo < m:
                prev = self.current_time
                if not pending and end is not None and prev >= end:
                    return
                cut = min(max(int(np.searchsorted(t, prev + dt, side="left")), lo), lo + n - have)
                if cut > lo:
                    pending.append(raw[2 * lo:2 * cut])
                    have += cut - lo
                    lo = cut
                if have == n or cut < m:
                    self.current_time = int(t[cut - 1]) if have == n else prev + dt
                    yield self._out(pending, prev)
                    pending, have = [], 0
        if pending:
            prev = self.current_time
            self.current_time = prev + dt
            yield self._out(pending, prev)
