"""NumPy event columns with a copying CPU DLPack exporter.

SDK event storage is immutable and native readers use it without the GIL.
DLPack consumers such as PyTorch write through tensors whatever read-only
flag the capsule carries, so each export is a private copy owned by its capsule.
The NumPy and buffer views stay read-only and share the storage.
"""
import mmap

import numpy as np

_HUGE = 1 << 22


class EventColumn(np.ndarray):
    """A read-only NumPy event column that exports CPU tensors as copies.

    ``torch.from_dlpack(column)`` returns a tensor with its own contiguous buffer,
    so in-place tensor operations never change the events.
    """

    def __dlpack_device__(self):
        return (1, 0)  # kDLCPU, device 0

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        """Export a copy; only a CPU device and no stream are supported.

        A legacy capsule is valid for every requested maximum DLPack version.
        ``copy=False`` is refused: a shared export would let the consumer write
        immutable event storage. NumPy owns the capsule and its destructor.
        """
        if stream is not None:
            raise BufferError("CPU DLPack export requires stream=None")
        if max_version is not None:
            if not (isinstance(max_version, tuple) and len(max_version) == 2
                    and all(type(v) is int for v in max_version)):
                raise TypeError("max_version must be a (major, minor) integer tuple")
            if any(v < 0 for v in max_version):
                raise ValueError("max_version must be nonnegative")
        if dl_device is not None:
            if not (isinstance(dl_device, tuple) and len(dl_device) == 2
                    and all(type(v) is int for v in dl_device)):
                raise TypeError("dl_device must be a (device_type, device_id) integer tuple")
            if dl_device != (1, 0):
                raise BufferError("event columns can only export to CPU device (1, 0)")
        if copy is not None and type(copy) is not bool:
            raise TypeError("copy must be True, False or None")
        if copy is False:
            raise BufferError("event column DLPack export always copies; immutable event storage is never shared")
        if any(stride < 0 for stride in self.strides):
            raise BufferError("negative strides are unsupported by the tensor bridge")
        return _copy(self).__dlpack__(stream=stream)


def _copy(array):
    if array.nbytes < _HUGE:
        return np.array(array, copy=True, subok=False)
    out = np.frombuffer(mmap.mmap(-1, array.nbytes), array.dtype).reshape(array.shape)
    out[...] = array
    return out


def _column(array):
    """Wrap the native read-only view while preserving dtype, shape and strides."""
    return array.view(EventColumn)
