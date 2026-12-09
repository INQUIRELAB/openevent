"""Native DLPack export: event columns and represented tensors reach PyTorch, NumPy and CuPy with no copy."""
import ctypes
import gc

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import _native
from event_vision_sdk import repr as R

torch = pytest.importorskip("torch", exc_type=ImportError)

COLUMNS = {"soa": {"x": ("uint16", 1), "y": ("uint16", 1), "p": ("uint8", 1), "t": ("int64", 1)},
           "aos": {"x": ("uint16", 8), "y": ("uint16", 8), "p": ("int16", 8), "t": ("int64", 2)}}


def events(layout, n=257):
    i = np.arange(n)
    ev = ue.Events.from_arrays(i % 17, i % 13, i % 2, i * 7 + 3, (17, 13))
    return ev if layout == "soa" else ev.as_aos()


def capsule_pointer(capsule, name):
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    return get(capsule, name)


class DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32),
                ("ndim", ctypes.c_int32), ("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16),
                ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.POINTER(ctypes.c_int64)),
                ("byte_offset", ctypes.c_uint64)]


class DLManagedVersioned(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32), ("ctx", ctypes.c_void_p),
                ("deleter", ctypes.c_void_p), ("flags", ctypes.c_uint64), ("tensor", DLTensor)]


@pytest.mark.parametrize("layout", ["soa", "aos"])
@pytest.mark.parametrize("name", ["x", "y", "p", "t"])
def test_columns_reach_torch_and_numpy_at_the_storage_address(layout, name):
    ev = events(layout)
    dtype, stride = COLUMNS[layout][name]
    buf = ev.to_dlpack(name)
    assert (buf.dtype, buf.strides, buf.shape, buf.read_only, buf.device) == (dtype, (stride,), (len(ev),), True, (1, 0))
    tensor = torch.from_dlpack(buf)
    assert buf.consumed
    assert tensor.data_ptr() == buf.data_ptr
    assert tensor.stride() == (stride,)
    np.testing.assert_array_equal(tensor.numpy(), getattr(ev, name).astype(dtype))
    again = ev.to_dlpack(name)
    array = np.from_dlpack(again)
    assert array.__array_interface__["data"] == (buf.data_ptr, True)
    assert not array.flags.writeable
    np.testing.assert_array_equal(array, getattr(ev, name).astype(dtype))


@pytest.mark.parametrize("layout", ["soa", "aos"])
def test_mapping_shares_every_column_and_packs_rows(layout):
    ev = events(layout)
    cols = ev.to_dlpack()
    assert list(cols) == ["x", "y", "p", "t"] and len(cols) == 4 and "t" in cols and "q" not in cols
    tensors = {k: torch.from_dlpack(v) for k, v in cols.items()}
    assert all(tensors[k].data_ptr() == cols[k].data_ptr for k in cols)
    packed = torch.from_dlpack(cols.packed())
    assert packed.dtype == torch.int64 and tuple(packed.shape) == (len(ev), 4)
    expected = np.stack([ev.x, ev.y, ev.p, ev.t], axis=1).astype(np.int64)
    np.testing.assert_array_equal(packed.numpy(), expected)
    np.testing.assert_array_equal(torch.from_dlpack(cols).numpy(), expected)


def test_tensor_outlives_the_events_and_the_buffer():
    ev = events("soa")
    expected = ev.t.copy()
    tensor = torch.from_dlpack(ev.to_dlpack("t"))
    del ev
    gc.collect()
    np.testing.assert_array_equal(tensor.numpy(), expected)


def test_copy_true_marks_the_capsule_copied_and_writable():
    ev = events("soa")
    shared = ev.to_dlpack("t")
    capsule = shared.__dlpack__(max_version=(1, 0), copy=True)
    head = DLManagedVersioned.from_address(capsule_pointer(capsule, b"dltensor_versioned"))
    assert (head.major, head.minor) == (1, 0)
    assert head.flags & 2 and not head.flags & 1
    assert head.tensor.data != shared.data_ptr
    copied = np.from_dlpack(ev.to_dlpack("t", copy=True))
    assert copied.flags.writeable
    copied[0] = -1
    assert ev.t[0] == 3


def test_versioned_capsule_is_v1_read_only_with_exact_tensor_fields():
    ev = events("aos")
    buf = ev.to_dlpack("t")
    capsule = buf.__dlpack__(max_version=(1, 0))
    head = DLManagedVersioned.from_address(capsule_pointer(capsule, b"dltensor_versioned"))
    tensor = head.tensor
    assert (head.major, head.minor, head.flags) == (1, 0, 1)
    assert (tensor.data + tensor.byte_offset, tensor.device_type, tensor.device_id) == (buf.data_ptr, 1, 0)
    assert (tensor.ndim, tensor.code, tensor.bits, tensor.lanes) == (1, 0, 64, 1)
    assert (tensor.shape[0], tensor.strides[0]) == (len(ev), 2)
    legacy = buf.__dlpack__()
    assert capsule_pointer(legacy, b"dltensor")


def test_requests_outside_the_cpu_contract_are_refused():
    buf = events("soa").to_dlpack("x")
    with pytest.raises(BufferError):
        buf.__dlpack__(stream=1)
    with pytest.raises(BufferError):
        buf.__dlpack__(dl_device=(2, 0))
    assert buf.__dlpack_device__() == (1, 0)


def test_event_column_dlpack_still_copies():
    column = events("soa").t
    with pytest.raises(BufferError):
        column.__dlpack__(copy=False)
    assert torch.from_dlpack(column).data_ptr() != column.__array_interface__["data"][0]


def test_represent_moves_the_tensor_without_a_copy():
    rec = ue.open(ue.sample_evt3_path())
    ev = rec.read()
    reference = ue.represent(ev, "voxel_grid", bins=5)
    buf = ue.represent(ev, "voxel_grid", bins=5, output="dlpack")
    assert isinstance(buf, _native.DLPackBuffer) and not buf.read_only
    assert buf.shape == reference.shape and buf.dtype == "float32" and buf.nbytes == reference.nbytes
    tensor = torch.from_dlpack(buf)
    assert tensor.data_ptr() == buf.data_ptr
    np.testing.assert_array_equal(tensor.numpy(), reference)
    for made in (rec.voxel_dlpack(bins=5), ev.voxel_dlpack(bins=5), rec.represent("voxel_grid", bins=5, output="dlpack")):
        out = torch.from_dlpack(made)
        assert out.data_ptr() == made.data_ptr
        np.testing.assert_array_equal(out.numpy(), reference)


@pytest.mark.parametrize("make", [R.voxel_grid, R.count_image, R.time_surface])
def test_repr_helpers_export_dlpack(make):
    ev = ue.open(ue.sample_evt3_path()).read()
    buf = make(ev, output="dlpack")
    tensor = torch.from_dlpack(buf)
    assert tensor.data_ptr() == buf.data_ptr
    np.testing.assert_array_equal(tensor.numpy(), np.asarray(make(ev), dtype=np.float32))


def test_dlpack_output_is_refused_where_no_dense_tensor_exists():
    ev = ue.open(ue.sample_evt3_path()).read()
    with pytest.raises(TypeError):
        ue.represent(ev, "stacked_histogram", output="dlpack")
    with pytest.raises(ValueError):
        R.voxel_grid(ev, output="arrow")


def test_cupy_refuses_host_memory_by_contract():
    cupy = pytest.importorskip("cupy", exc_type=ImportError)
    buf = events("soa").to_dlpack("t")
    with pytest.raises((TypeError, BufferError, RuntimeError)):
        cupy.from_dlpack(buf)
    np.testing.assert_array_equal(cupy.asnumpy(cupy.asarray(buf.numpy())), events("soa").t)


@pytest.mark.parametrize("layout", ["soa", "aos"])
def test_dlpack_events_name_their_columns_and_adopt_into_frameworks(layout):
    ev = events(layout)
    cols = ev.to_dlpack()
    assert cols.n == len(ev)
    for name in ("x", "y", "p", "t"):
        buf = getattr(cols, name)
        assert buf.data_ptr == cols[name].data_ptr
        assert torch.from_dlpack(buf).data_ptr() == buf.data_ptr
    as_torch = cols.to_torch()
    as_numpy = cols.to_numpy()
    for name in ("x", "y", "p", "t"):
        assert as_torch[name].data_ptr() == cols[name].data_ptr
        assert as_numpy[name].__array_interface__["data"][0] == cols[name].data_ptr
        np.testing.assert_array_equal(as_numpy[name], np.asarray(ev[name]))
    packed = cols.to_torch(packed=True)
    assert tuple(packed.shape) == (len(ev), 4) and packed.data_ptr() == cols.packed().data_ptr
    assert cols.t.to_torch().data_ptr() == cols.t.data_ptr and cols.x.to_numpy().base is not None


def test_dlpack_events_to_jax_shares_memory_when_jax_is_present():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    cols = events("soa").to_dlpack()
    arrays = cols.to_jax()
    for name in ("x", "t"):
        assert arrays[name].unsafe_buffer_pointer() == cols[name].data_ptr
        np.testing.assert_array_equal(np.asarray(arrays[name]), cols[name].numpy())


def test_writable_voxel_buffer_is_strictly_move_only():
    import concurrent.futures
    ev = ue.open(ue.sample_evt3_path()).read()
    buf = ue.represent(ev, "voxel_grid", bins=5, output="dlpack")
    def claim(_):
        try:
            return torch.from_dlpack(buf).data_ptr()
        except (BufferError, RuntimeError):
            return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        ptrs = list(ex.map(claim, range(8)))
    winners = [p for p in ptrs if p is not None]
    assert winners == [buf.data_ptr]
    with pytest.raises(BufferError):
        torch.from_dlpack(buf)
    copied = torch.from_dlpack(buf.__dlpack__(copy=True))
    copied_np = np.from_dlpack(buf, copy=True)
    assert copied_np.__array_interface__["data"][0] != buf.data_ptr
    assert copied.data_ptr() != buf.data_ptr


def test_event_column_dlpack_pages_are_hardware_read_only_by_default():
    import os, sys
    if sys.platform != "linux":
        pytest.skip("Linux page protection check")
    ev = events("soa", n=8192)
    buf = ev.to_dlpack("t")
    addr = buf.data_ptr
    perms = None
    with open("/proc/self/maps", encoding="utf-8") as f:
        for line in f:
            span, perm = line.split()[:2]
            lo, hi = (int(v, 16) for v in span.split("-"))
            if lo <= addr < hi:
                perms = perm
                break
    assert perms is not None and "w" not in perms, f"expected read-only mapping for {hex(addr)}, got {perms}"
