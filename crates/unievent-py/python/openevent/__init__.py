"""OpenEvent: every event-camera file and dataset through one call, tensors into PyTorch, NumPy, CuPy and JAX with no copy.

>>> import openevent
>>> rec = openevent.open(openevent.sample_evt3_path())
>>> ev = rec.read()
>>> buf = openevent.represent(ev, "voxel_grid", output="dlpack")      # torch.from_dlpack(buf) shares its memory
>>> import openevent.compat.tonic as tonic                             # the Tonic 1.7 API, vectorized

``openevent.open`` takes a file in any registered format or a dataset folder (Gen1, 1Mpx, DSEC, M3ED, FRED,
N-Caltech101, N-MNIST) and returns a ``Recording`` or a ``DatasetView``. Everything in ``event_vision_sdk`` is here too.
"""
from event_vision_sdk import *  # noqa: F401,F403
from event_vision_sdk import __all__ as _sdk_all
from event_vision_sdk import sample_evt3_path
from event_vision_sdk._native import DLPackBuffer, DLPackEvents
from event_vision_sdk._universal import LAYOUTS, DatasetView, Sample, detect
from event_vision_sdk._universal import open  # noqa: A001

_RUNTIME = ("serve", "stream", "theory")
_STREAM_TYPES = ("EventStreamHandle", "EventWindow")


def to_dlpack(obj, field=None, *, copy=False):
    """A DLPack exporter for ``obj`` with no copy: ``Events`` give their columns (``field`` picks one), a ``Recording``
    is read first, a ``DLPackBuffer`` or ``DLPackEvents`` is returned as it is."""
    from event_vision_sdk import Events, Recording
    if isinstance(obj, (DLPackBuffer, DLPackEvents)):
        return obj
    if isinstance(obj, Recording):
        obj = obj.read(layout="soa")
    if isinstance(obj, Events):
        return obj.to_dlpack(field, copy=copy)
    raise TypeError(f"to_dlpack takes Events, a Recording or a DLPack buffer, not {type(obj).__name__}")


_SUBMODULES = ("models", "datasets", "bench")


def __getattr__(name):
    if name in _SUBMODULES or name in _RUNTIME:
        import importlib
        return importlib.import_module(f"{__name__}.{name}")
    if name in _STREAM_TYPES:
        from event_vision_sdk import stream as _stream
        return getattr(_stream, name)
    import event_vision_sdk
    return getattr(event_vision_sdk, name)


def __dir__():
    return sorted({*globals(), *_SUBMODULES, *_RUNTIME, *_STREAM_TYPES})


__all__ = sorted({*_sdk_all, "DLPackBuffer", "DLPackEvents", "DatasetView", "EventStreamHandle", "EventWindow", "LAYOUTS",
                  "Sample", "detect", "open", "sample_evt3_path", "serve", "stream", "theory", "to_dlpack"})
