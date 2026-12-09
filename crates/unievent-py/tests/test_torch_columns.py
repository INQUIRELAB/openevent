"""DLPack exports copies of immutable event storage; the NumPy views stay shared and read-only."""
import gc
import subprocess
import sys
import textwrap
import weakref

import numpy as np
import pytest

import event_vision_sdk as ue

torch = pytest.importorskip("torch", exc_type=ImportError)


def events(layout="soa", n=8):
    ev = ue.Events.from_arrays(np.arange(n) % 4, np.arange(n) % 3,
                               np.arange(n) % 2, np.arange(n) * 7, (4, 3))
    return ev if layout == "soa" else ev.as_aos()


@pytest.mark.parametrize("layout", ["aos", "soa"])
@pytest.mark.parametrize("name", ["x", "y", "p", "t"])
@pytest.mark.parametrize("selection", [slice(None), slice(1, 7, 2), slice(0, 0)])
def test_dlpack_columns_copy_storage_with_exact_values(layout, name, selection):
    ev = events(layout)
    column = getattr(ev, name)[selection]
    tensor = torch.from_dlpack(column)
    assert column.__dlpack_device__() == (1, 0)
    assert isinstance(column, np.ndarray)
    assert tensor.numpy().dtype == column.dtype
    np.testing.assert_array_equal(tensor.numpy(), column)
    if len(column):
        assert tensor.data_ptr() != column.__array_interface__["data"][0], "DLPack must not share event storage"
        assert tensor.is_contiguous()


@pytest.mark.parametrize("layout", ["aos", "soa"])
def test_column_numpy_and_buffer_stay_read_only(layout):
    ev = events(layout)
    for column in [ev.x, ev["y"], *ev.columns().values()]:
        assert not column.flags.writeable
        assert column.__array_interface__["data"][1]
        assert memoryview(column).readonly
        with pytest.raises(ValueError):
            column[0] = 0
        with pytest.raises(ValueError):
            column.setflags(write=True)
        tensor = torch.from_dlpack(column)
        assert not column.flags.writeable, "DLPack must preserve NumPy read-only state"
        mutable = tensor.clone()
        mutable[0] = 0  # Caller-owned training buffers may be changed.


@pytest.mark.parametrize("layout", ["aos", "soa"])
def test_tensor_outlives_column_and_events(layout):
    ev = events(layout)
    column = ev.t[1::2]
    expected = column.copy()
    held = weakref.ref(column)
    tensor = torch.from_dlpack(column)
    del column, ev
    gc.collect()
    assert held() is None, "an exported copy must not retain the event owner"
    np.testing.assert_array_equal(tensor.numpy(), expected)


def test_dlpack_export_cannot_change_events():
    code = textwrap.dedent("""
        import numpy as np, torch, event_vision_sdk as ue
        n = 8
        ev = ue.Events.from_arrays(np.arange(n) % 4, np.arange(n) % 3, np.arange(n) % 2, np.arange(n) * 7, (4, 3))
        before = ev.t.copy()
        t = torch.from_dlpack(ev.t)
        t.sub_(t[0] + 1)
        print("SAME" if np.array_equal(ev.t, before) else "CHANGED")
    """)
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and run.stdout.split() == ["SAME"], f"DLPACK_EXPORT_MUST_NOT_SHARE_IMMUTABLE_STORAGE: {run.returncode} {run.stdout} {run.stderr[-300:]}"


def test_dlpack_keywords_and_copy_contract():
    column = events().t
    class WithKeywords:
        def __dlpack_device__(self):
            return column.__dlpack_device__()

        def __dlpack__(self, **kwargs):
            return column.__dlpack__(max_version=(1, 0), dl_device=(1, 0), copy=True, **kwargs)

    tensor = torch.from_dlpack(WithKeywords())
    assert tensor.data_ptr() != column.__array_interface__["data"][0]
    np.testing.assert_array_equal(tensor.numpy(), column)
    with pytest.raises(BufferError, match="copies"):
        column.__dlpack__(copy=False)
    with pytest.raises(BufferError, match="CPU"):
        column.__dlpack__(dl_device=(2, 0))
    with pytest.raises(BufferError, match="stream"):
        column.__dlpack__(stream=1)
    with pytest.raises(TypeError, match="unexpected"):
        column.__dlpack__(unknown=True)


@pytest.mark.parametrize("value", [(1,), (-1, 0), (1, "0"), [1, 0], (True, 0)])
def test_dlpack_rejects_invalid_version(value):
    with pytest.raises((TypeError, ValueError), match="max_version"):
        events().x.__dlpack__(max_version=value)


@pytest.mark.parametrize("value", [0, "false", 1])
def test_dlpack_rejects_non_boolean_copy(value):
    with pytest.raises(TypeError, match="copy"):
        events().x.__dlpack__(copy=value)


def test_dlpack_rejects_negative_strides_before_consumer():
    with pytest.raises(BufferError, match="negative"):
        events().t[::-1].__dlpack__()


@pytest.mark.parametrize("kwargs, error_type", [
    ({"stream": 1}, BufferError),
    ({"max_version": (1,)}, TypeError),
    ({"max_version": (-1, 0)}, ValueError),
    ({"dl_device": [1, 0]}, TypeError),
    ({"dl_device": (2, 0)}, BufferError),
    ({"copy": 1}, TypeError),
    ({"copy": False}, BufferError),
], ids=["stream", "version_type", "version_negative", "device_type", "device", "copy_type", "copy"])
def test_today_dlpack_protocol_validation(kwargs, error_type):
    error = None
    try:
        events().t.__dlpack__(**kwargs)
    except Exception as exc:
        error = exc
    assert isinstance(error, error_type), "DLPACK_ARGUMENT_CONTRACT_MUST_BE_ENFORCED"


def test_today_dlpack_negative_stride_guard():
    error = None
    try:
        events().t[::-1].__dlpack__()
    except Exception as exc:
        error = exc
    assert isinstance(error, BufferError) and "negative" in str(error), "DLPACK_NEGATIVE_STRIDES_MUST_BE_REJECTED"


def test_reader_can_close_before_tensor_is_used(tmp_path):
    path = tmp_path / "lifetime.dat"
    original = events("aos")
    ue.write_dat(str(path), original)
    reader = ue.open(str(path))
    ev = reader.read()
    column = ev.x
    expected = column.copy()
    tensor = torch.from_dlpack(column)
    del reader, ev, column
    gc.collect()
    np.testing.assert_array_equal(tensor.numpy(), expected)
