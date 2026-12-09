import json
import os

import numpy as np

try:
    import datasets as _datasets
    import pyarrow as pa
    from datasets.table import InMemoryTable as _InMemoryTable
except ImportError as error:
    raise ImportError("Hugging Face support requires pip install 'event-vision-sdk[hf]'") from error

from . import arrow as _arrow
from ._native import Events as _Events

__all__ = ["from_dataset", "to_dataset", "window"]

_FIELDS = ("x", "y", "p", "t")
_KEY = "event_vision_sdk"


def _events(source):
    if isinstance(source, _Events):
        return source if source.layout == "soa" else source.as_soa()
    import event_vision_sdk as _ue
    if isinstance(source, (str, bytes, os.PathLike)):
        return _ue.read(source, layout="soa")
    return _ue.Events.from_records(np.asarray(source))


def _time_offsets(times, span):
    if len(times) and np.any(times[1:] < times[:-1]):
        raise ValueError("time windows require nondecreasing timestamps")
    bins = times // span
    edges = np.flatnonzero(bins[1:] != bins[:-1]) + 1
    if not len(times):
        return np.zeros(1, np.int64), bins
    return np.concatenate(([0], edges, [len(times)])).astype(np.int64), bins


def _int_time(table):
    t = table.column("t")
    if pa.types.is_timestamp(t.type) or pa.types.is_duration(t.type):
        t = pa.chunked_array([c.view(pa.int64()) for c in t.chunks], pa.int64())
        table = table.set_column(table.schema.get_field_index("t"), "t", t)
    return table


def _info(events, extra):
    meta = {"geometry": list(events.geometry), "time_unit": events.time_unit, **extra}
    return _datasets.DatasetInfo(description=json.dumps({_KEY: meta}))


def to_dataset(source, *, window_us=None, n_events=None):
    if window_us is not None and n_events is not None:
        raise ValueError("choose at most one of window_us or n_events")
    events = _events(source)
    table = _int_time(_arrow.to_arrow(events))
    if window_us is None and n_events is None:
        return _datasets.Dataset(_InMemoryTable(table), info=_info(events, {"rows": "events"}))
    times = np.asarray(events.t)
    if n_events is not None:
        offsets = np.append(np.arange(0, len(times), int(n_events), dtype=np.int64), len(times))
        starts, stops = offsets[:-1], offsets[1:]
    else:
        span = int(window_us) * (1000 if events.time_unit == "ns" else 1)
        offsets, bins = _time_offsets(times, span)
        starts = bins[offsets[:-1]] * span
        stops = starts + span
    large = len(times) >= 2 ** 31
    offset_array = pa.array(offsets, pa.int64() if large else pa.int32())
    lists = pa.LargeListArray if large else pa.ListArray
    data = {f: lists.from_arrays(offset_array, table.column(f).combine_chunks()) for f in _FIELDS}
    data["window_start"] = pa.array(starts, pa.int64())
    data["window_stop"] = pa.array(stops, pa.int64())
    data["event_count"] = pa.array(np.diff(offsets), pa.int64())
    windowed = pa.table(data, metadata=table.schema.metadata)
    unit = "events" if n_events is not None else events.time_unit
    return _datasets.Dataset(_InMemoryTable(windowed), info=_info(events, {"rows": "windows", "window_unit": unit}))


def _meta(dataset):
    try:
        return json.loads(dataset.info.description or "{}").get(_KEY, {})
    except (ValueError, AttributeError):
        return {}


def _table(dataset):
    if dataset._indices is not None:
        dataset = dataset.flatten_indices()
    return dataset.data.table


def from_dataset(dataset, geometry=None, time_unit=None):
    meta = _meta(dataset)
    geometry = geometry if geometry is not None else (tuple(meta["geometry"]) if "geometry" in meta else None)
    time_unit = time_unit if time_unit is not None else meta.get("time_unit")
    table = _table(dataset)
    if pa.types.is_list(table.schema.field("x").type) or pa.types.is_large_list(table.schema.field("x").type):
        table = pa.table({f: pa.concat_arrays([c.flatten() for c in table.column(f).chunks])
                          if table.column(f).num_chunks else pa.array([], table.schema.field(f).type.value_type)
                          for f in _FIELDS}, metadata=table.schema.metadata)
    return _arrow.from_arrow(table, geometry=geometry, time_unit=time_unit)


def window(dataset, index, geometry=None, time_unit=None):
    return from_dataset(dataset.select([index]), geometry=geometry, time_unit=time_unit)
