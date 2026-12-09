import numpy as np

try:
    import pyarrow as pa
except ImportError as error:
    raise ImportError("Arrow support requires pip install 'event-vision-sdk[pyarrow]'") from error

from ._native import Events

__all__ = ["columns", "from_arrow", "geometry_of", "time_unit_of", "to_arrow", "to_batches"]

_FIELDS = ("x", "y", "p", "t")


def to_arrow(events):
    return pa.table(events)


def to_batches(stream):
    return pa.RecordBatchReader.from_stream(stream)


def _table(data):
    if isinstance(data, pa.Table):
        return data
    if isinstance(data, pa.RecordBatch):
        return pa.Table.from_batches([data])
    if isinstance(data, pa.RecordBatchReader):
        return data.read_all()
    return pa.table(data)


def _numpy(column):
    chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
    array = chunks[0] if len(chunks) == 1 else pa.concat_arrays(chunks)
    if array.null_count:
        raise ValueError("event columns hold nulls")
    if pa.types.is_timestamp(array.type) or pa.types.is_duration(array.type):
        array = array.view(pa.int64())
    if pa.types.is_boolean(array.type):
        return array.to_numpy(zero_copy_only=False).astype(np.uint8)
    return array.to_numpy(zero_copy_only=True)


def columns(data):
    table = _table(data)
    missing = [f for f in _FIELDS if f not in table.column_names]
    if missing:
        raise ValueError(f"the table has no event column {missing[0]!r}; it needs x, y, p and t")
    return {f: _numpy(table.column(f)) for f in _FIELDS}


def geometry_of(data):
    text = (_table(data).schema.metadata or {}).get(b"event_vision_sdk.geometry")
    if text is None:
        return None
    width, height = text.decode().split("x")
    return int(width), int(height)


def time_unit_of(data):
    field = _table(data).schema.field("t")
    if pa.types.is_timestamp(field.type) or pa.types.is_duration(field.type):
        if field.type.unit not in ("us", "ns"):
            raise ValueError(f"t is in {field.type.unit}; events take us or ns")
        return field.type.unit
    unit = (field.metadata or {}).get(b"event_vision_sdk.time_unit")
    return unit.decode() if unit else "us"


def from_arrow(data, geometry=None, time_unit=None):
    table = _table(data)
    c = columns(table)
    return Events.from_arrays(c["x"], c["y"], c["p"], c["t"],
                              geometry if geometry is not None else geometry_of(table),
                              time_unit if time_unit is not None else time_unit_of(table))
