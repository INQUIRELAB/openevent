import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")

import event_vision_sdk as ue

FIELDS = ("x", "y", "p", "t")


@pytest.fixture(scope="module", params=["data/sparklers.raw", "data_extra/hdf5/sparklers.hdf5"])
def real(ref_dir, request):
    return ue.read(str(ref_dir / request.param), layout="soa")


def _same(a, b):
    assert len(a) == len(b)
    for f in FIELDS:
        assert np.array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f))), f


def test_export_is_zero_copy(real):
    table = ue.arrow.to_arrow(real)
    for f in FIELDS:
        column = table.column(f)
        assert column.num_chunks == 1
        assert column.chunks[0].buffers()[1].address == np.asarray(getattr(real, f)).ctypes.data, f
        assert np.shares_memory(ue.arrow.columns(table)[f], np.asarray(getattr(real, f))), f


def test_export_carries_geometry_and_unit(real):
    table = ue.arrow.to_arrow(real)
    assert ue.arrow.geometry_of(table) == real.geometry
    assert ue.arrow.time_unit_of(table) == real.time_unit


def test_import_round_trip(real):
    back = ue.arrow.from_arrow(ue.arrow.to_arrow(real))
    _same(back, real)
    assert back.geometry == real.geometry and back.time_unit == real.time_unit


def test_import_copies_once(real):
    table = ue.arrow.to_arrow(real)
    back = ue.arrow.from_arrow(table)
    assert not np.shares_memory(np.asarray(back.t), np.asarray(real.t))


def test_import_plain_table(real):
    cols = {f: np.asarray(getattr(real, f)) for f in FIELDS}
    table = pa.table({"x": cols["x"].astype(np.int32), "y": cols["y"].astype(np.int32),
                      "p": cols["p"].astype(bool), "t": cols["t"].astype(np.int64)})
    back = ue.arrow.from_arrow(table, geometry=real.geometry)
    _same(back, real)
    assert back.time_unit == "us"


def test_import_batches_and_reader(ref_dir, real):
    path = str(ref_dir / "data" / "sparklers.raw")
    reader = ue.arrow.to_batches(ue.open(path).stream(n_events=7000, layout="soa"))
    assert isinstance(reader, pa.RecordBatchReader)
    back = ue.arrow.from_arrow(reader)
    _same(back, ue.read(path, layout="soa"))
    batch = ue.arrow.to_arrow(real).to_batches()[0]
    assert batch.num_rows == len(real)
    _same(ue.arrow.from_arrow(batch), real)


def test_import_rejects_missing_and_nulls():
    with pytest.raises(ValueError, match="no event column"):
        ue.arrow.from_arrow(pa.table({"x": [1], "y": [1], "p": [1]}))
    with pytest.raises(ValueError, match="nulls"):
        ue.arrow.from_arrow(pa.table({"x": pa.array([1, None], pa.uint16()), "y": [1, 1], "p": [1, 1], "t": [1, 2]}))
