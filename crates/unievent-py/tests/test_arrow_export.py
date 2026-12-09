"""Events and chunk streams are Arrow C Data producers: consumers read the event storage itself, no copy."""
import sys
import ctypes
import gc

import numpy as np
import pytest

import event_vision_sdk as ue

from conftest import synth_arrays

COLS = ("x", "y", "p", "t")
FORMATS = {"x": b"S", "y": b"S", "p": b"C", "t": b"tsu:"}


class ArrowSchema(ctypes.Structure):
    pass


ArrowSchema._fields_ = [("format", ctypes.c_char_p), ("name", ctypes.c_char_p), ("metadata", ctypes.c_void_p),
                        ("flags", ctypes.c_int64), ("n_children", ctypes.c_int64),
                        ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
                        ("dictionary", ctypes.c_void_p), ("release", ctypes.c_void_p), ("private_data", ctypes.c_void_p)]


class ArrowArray(ctypes.Structure):
    pass


ArrowArray._fields_ = [("length", ctypes.c_int64), ("null_count", ctypes.c_int64), ("offset", ctypes.c_int64),
                       ("n_buffers", ctypes.c_int64), ("n_children", ctypes.c_int64),
                       ("buffers", ctypes.POINTER(ctypes.c_void_p)),
                       ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
                       ("dictionary", ctypes.c_void_p), ("release", ctypes.c_void_p), ("private_data", ctypes.c_void_p)]

_get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_get_pointer.restype = ctypes.c_void_p
_get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def capsule(obj, name, kind):
    return kind.from_address(_get_pointer(obj, name))


def events(layout="soa", n=5000):
    x, y, p, t = synth_arrays(n, 640, 480, seed=7)
    ev = ue.Events.from_arrays(x, y, p, t, (640, 480))
    return ev if layout == "soa" else ev.as_aos()


def ptr(column):
    return column.__array_interface__["data"][0]


@pytest.mark.parametrize("sel", [slice(None), slice(3, 4001), slice(0, 0)])
@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_column_events_export_their_storage(sel):
    ev = events()[sel]
    schema_capsule, array_capsule = ev.__arrow_c_array__()
    schema, array = capsule(schema_capsule, b"arrow_schema", ArrowSchema), capsule(array_capsule, b"arrow_array", ArrowArray)
    assert schema.format == b"+s" and schema.n_children == 4
    assert array.length == len(ev) and array.n_children == 4 and array.null_count == 0
    for i, c in enumerate(COLS):
        field, child = schema.children[i].contents, array.children[i].contents
        assert (field.name, field.format) == (c.encode(), FORMATS[c])
        assert (child.length, child.null_count, child.n_buffers) == (len(ev), 0, 2)
        column = getattr(ev, c)
        if len(ev):
            assert child.buffers[1] + child.offset * column.itemsize == ptr(column), "ARROW_CAPSULE_MUST_SHARE_EVENT_STORAGE"


def test_export_keeps_storage_alive_and_releases_it():
    ev = events()
    expected = ev.t.copy()
    schema_capsule, array_capsule = ev.__arrow_c_array__()
    child = capsule(array_capsule, b"arrow_array", ArrowArray).children[3].contents
    address = child.buffers[1] + child.offset * 8
    del ev
    gc.collect()
    np.testing.assert_array_equal(np.ctypeslib.as_array((ctypes.c_int64 * len(expected)).from_address(address)), expected)
    del schema_capsule, array_capsule, child


@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_record_events_export_one_column_copy():
    ev = events("aos")
    kept = ev.__arrow_c_array__(), ev.__arrow_c_array__()
    first, again = (capsule(k[1], b"arrow_array", ArrowArray) for k in kept)
    for i in range(4):
        assert first.children[i].contents.buffers[1] == again.children[i].contents.buffers[1]


def test_schema_carries_unit_and_geometry():
    pa = pytest.importorskip("pyarrow")
    ev = events()
    schema = pa.schema(ev)
    assert [f.name for f in schema] == list(COLS)
    assert [f.type for f in schema] == [pa.uint16(), pa.uint16(), pa.uint8(), pa.timestamp("us")]
    assert schema.field("t").metadata == {b"event_vision_sdk.time_unit": b"us"}
    assert schema.metadata == {b"event_vision_sdk.geometry": b"640x480"}


@pytest.mark.parametrize("layout", ["soa", "aos"])
@pytest.mark.parametrize("sel", [slice(None), slice(11, 4093)])
def test_pyarrow_reads_events_without_copy(layout, sel):
    pa = pytest.importorskip("pyarrow")
    ev = events(layout)[sel]
    table = pa.table(ev)
    batch = pa.record_batch(ev)
    assert table.num_rows == batch.num_rows == len(ev)
    for c in COLS:
        (chunk,) = table.column(c).chunks
        np.testing.assert_array_equal(chunk.to_numpy().astype(np.int64), getattr(ev, c).astype(np.int64))
        if layout == "soa":
            assert chunk.buffers()[1].address + chunk.offset * chunk.type.byte_width == ptr(getattr(ev, c))
            assert batch.column(c).buffers()[1].address == chunk.buffers()[1].address


def test_pyarrow_allocates_nothing_for_column_events():
    pa = pytest.importorskip("pyarrow")
    ev = events()
    before = pa.total_allocated_bytes()
    table = pa.table(ev)
    assert pa.total_allocated_bytes() == before
    del table


def test_polars_reads_events_without_copy():
    pl = pytest.importorskip("polars")
    ev = events()[5:4990]
    df = pl.DataFrame(ev)
    assert df.columns == list(COLS) and df.height == len(ev)
    for c in COLS:
        assert ptr(df[c].to_numpy(allow_copy=False)) == ptr(getattr(ev, c))


def test_duckdb_scans_events():
    duckdb = pytest.importorskip("duckdb")
    ev = events()
    got = duckdb.sql("SELECT count(*), sum(x::BIGINT), sum(p::BIGINT), sum(epoch_us(t)) FROM ev").fetchone()
    assert got == (len(ev), int(ev.x.sum(dtype=np.int64)), int(ev.p.sum(dtype=np.int64)), int(ev.t.sum()))


@pytest.fixture
def raw_file(tmp_path):
    x, y, p, t = synth_arrays(60_000, 320, 320, seed=11)
    path = tmp_path / "s.raw"
    ue.write_raw(str(path), ue.Events.from_arrays(x, y, p, t, (320, 320)))
    return path


@pytest.mark.parametrize("layout", ["soa", "aos"])
def test_chunk_stream_is_an_arrow_stream(raw_file, layout):
    pa = pytest.importorskip("pyarrow")
    whole = ue.open(str(raw_file)).read(layout="soa")
    reader = pa.RecordBatchReader.from_stream(ue.open(str(raw_file)).stream(n_events=7000, layout=layout))
    before = pa.total_allocated_bytes()
    batches = list(reader)
    if layout == "soa":
        assert pa.total_allocated_bytes() == before
    assert [b.num_rows for b in batches][:-1] == [7000] * (len(batches) - 1)
    table = pa.Table.from_batches(batches)
    for c in COLS:
        np.testing.assert_array_equal(table.column(c).to_numpy().astype(np.int64), getattr(whole, c).astype(np.int64))


def test_duckdb_and_polars_read_a_chunk_stream(raw_file):
    duckdb = pytest.importorskip("duckdb")
    pl = pytest.importorskip("polars")
    whole = ue.open(str(raw_file)).read(layout="soa")
    stream = ue.open(str(raw_file)).stream(n_events=7000, layout="soa")
    assert duckdb.sql("SELECT count(*), sum(epoch_us(t)) FROM stream").fetchone() == (len(whole), int(whole.t.sum()))
    df = pl.DataFrame(ue.open(str(raw_file)).stream(layout="soa"))
    np.testing.assert_array_equal(df["t"].to_numpy().astype(np.int64), whole.t)
