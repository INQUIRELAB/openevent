import numpy as np

from ._native import EVENT_DTYPE as _EVENT_DTYPE
from ._native import Events as _Events

__all__ = ["Apply", "Transform", "from_tonic", "sensor_size", "to_tonic"]


def sensor_size(events):
    width, height = events.geometry
    return (width, height, 2)


def to_tonic(events, dtype=None, copy=False):
    if isinstance(events, _Events):
        records = events.records if events.layout == "aos" else events.as_aos().records
    else:
        records = np.asarray(events)
    if dtype is not None and np.dtype(dtype) != records.dtype:
        out = np.empty(len(records), dtype=dtype)
        for name in out.dtype.names:
            out[name] = records[name]
        return out
    return records.copy() if copy else records


def from_tonic(array, sensor_size=None, time_unit="us"):
    array = np.asarray(array)
    if array.dtype == _EVENT_DTYPE:
        records = array
    else:
        missing = [f for f in ("x", "y", "t", "p") if f not in (array.dtype.names or ())]
        if missing:
            raise ValueError(f"tonic events need the fields x, y, t and p; {missing[0]!r} is missing")
        records = np.empty(len(array), dtype=_EVENT_DTYPE)
        for name in ("x", "y", "p", "t"):
            records[name] = array[name]
    geometry = None if sensor_size is None else (int(sensor_size[0]), int(sensor_size[1]))
    return _Events.from_records(records, geometry, time_unit)


class Transform:
    def __init__(self, transform, sensor_size=None, seed=None):
        self.transform = transform
        self.sensor_size = None if sensor_size is None else tuple(sensor_size)
        self.seed = seed

    def __call__(self, events):
        dtype = events.dtype
        kwargs = {} if self.seed is None else {"seed": self.seed}
        out = self.transform(from_tonic(events, self.sensor_size), **kwargs)
        return to_tonic(out, dtype=dtype)

    def __repr__(self):
        return f"event_vision_sdk.tonic.Transform({self.transform!r})"


class Apply:
    def __init__(self, transform, dtype=None):
        self.transform = transform
        self.dtype = dtype

    def __call__(self, events):
        return self.transform(to_tonic(events, dtype=self.dtype))

    def __repr__(self):
        return f"event_vision_sdk.tonic.Apply({self.transform!r})"
