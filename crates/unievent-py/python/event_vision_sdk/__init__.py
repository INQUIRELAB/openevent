"""event_vision_sdk: an event-camera SDK for Python.

Read RAW (EVT 2.0 / 2.1 / 3.0), ``.dat``, AEDAT4, HDF5/ECF files and MCAP archives; iterate them in time windows
or event counts with numpy zero copy; keep a loss ledger of everything that was not delivered; build event count
images, time surfaces and voxel grids; filter noise; write RAW, ``.dat`` and archive files; capture live from a
GenX320.

>>> import event_vision_sdk as ue
>>> for ev in ue.open("recording.raw").stream(delta_t=10_000):   # doctest: +SKIP
...     print(len(ev), ev["t"][0])

For an agent or a script that must settle what a file is before it reads it, ``event_vision_sdk.agent`` answers each call
with a typed receipt: the format, geometry and ledger, where each value came from, and the candidates when the file
does not settle one. ``ue.diagnose(path)`` names a file's damage and what can be recovered.

>>> plan = ue.agent.open_plan("recording.raw")                   # doctest: +SKIP
>>> print(ue.diagnose("damaged.aedat4").receipt["explain"])      # doctest: +SKIP
"""
import os as _os_init
import sys as _sys
from importlib import import_module as _import_module

if _os_init.name == "posix" and "numpy" not in _sys.modules:
    import resource as _resource
    _as_lim = _resource.getrlimit(_resource.RLIMIT_AS)[0]
    if _as_lim != _resource.RLIM_INFINITY and _as_lim < (16 << 30):
        _cap = str(max(1, min(8, _as_lim // (512 << 20))))
        _saved = {}
        for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            _v = _os_init.environ.get(_k)
            if _v is None or (not _v.isdigit()) or int(_v) > int(_cap):
                _saved[_k] = _v
                _os_init.environ[_k] = _cap
        try:
            import numpy as _np_init
            del _np_init
        finally:
            for _k, _v in _saved.items():
                if _v is None:
                    _os_init.environ.pop(_k, None)
                else:
                    _os_init.environ[_k] = _v
        del _cap, _saved, _k, _v
    del _resource, _as_lim
del _os_init

from . import _native as _n
from ._native import (
    EVENT_DTYPE,
    Events,
    EventStream,
    EventWindows,
    Filter,
    Ledger,
    ReadError,
    WriteError,
    Recording,
    SparseTensor,
    __version__,
    decode,
    encode,
    register_format,
    write_dat,
    write_raw,
)

from . import archive
live = _n.live
live.usb_preflight = _n.usb_preflight
_sys.modules[__name__ + ".archive"] = archive
_sys.modules[__name__ + ".live"] = live


_MOVED = {"Incident": "evidence", "Interval": "evidence", "LossRecord": "evidence", "Witness": "evidence",
          "xdc1_decode": "archive", "xdc1_encode": "archive", "usb_preflight": "live",
          "Certificate": "cert", "certify": "cert", "seal": "cert"}


def __getattr__(name):
    if name == "pretrained":
        return _import_module(".models", __name__).pretrained
    if name in _MOVED:
        return getattr(_import_module("." + _MOVED[name], __name__), name)
    if name in ("agent", "arrow", "baf", "cert", "compat", "contracts", "corners", "cuda", "datasets", "evidence", "flow", "gpu", "gpu_store", "hf", "learned", "lightning", "metrics", "models", "motion", "opc", "opc_chain", "opc_cpu", "opc_ops", "openeb", "ops", "receipt", "recon", "repr", "rvt", "serve", "sim", "sim_esim", "store", "stream", "tensor_cpu", "theory", "tonic", "torch", "transforms"):
        module = _import_module("." + name, __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from ._arena import Arena
def sample_evt3_path():
    import pathlib
    return pathlib.Path(__file__).resolve().parent / "fixtures" / "sample_moving_box.raw"
from . import input as _input


def represent(events, kind, *, contract=None, receipt=None, source=None, stream=None, offset=None, **kwargs):
    if contract is not None:
        _import_module(".contracts", __name__).enforce(contract, "represent", needs=kind, events=events, geometry=kwargs.get("geometry"))
    if receipt is None or receipt is False:
        if source is not None or stream is not None or offset is not None:
            raise TypeError("source=, stream= and offset= describe a receipt; pass receipt=True or receipt='full'")
        return _n.represent(events, kind, **kwargs)
    r = _import_module(".receipt", __name__)
    r._mode(receipt)
    report = kwargs.pop("report", False)
    out = _n.represent(events, kind, report=kind != "hats", **kwargs)
    return r._for_represent(events, kind, kwargs, out, report, receipt, source, stream, offset)


represent.__doc__ = _n.represent.__doc__


def write(path, events, *, contract=None, on_violation="refuse", header=None, **kwargs):
    if contract is not None:
        c = _import_module(".contracts", __name__)
        contract = c.enforce(contract, "convert", on_violation, events=events, geometry=kwargs.get("geometry"))
        header = {**(header or {}), "event_vision_sdk.contracts": c.carried(contract, "convert", "event_exact", archive.hops(contract, header))}
    return _n.write(path, events, header=header, **kwargs)


write.__doc__ = _n.write.__doc__


from . import _video
from ._video import simulate
import abc as _abc
import io as _io
import os as _os


class Source(_abc.ABC):
    """What :func:`open` returns: a finite :class:`Recording` or a live ``Camera``."""
    pass


Source.register(Recording)
Source.register(live.Camera)


def sources():
    """Every scheme :func:`open` accepts, with ``available`` and, when it is not, ``why_not``."""
    return _n.sources()


class _Formats(list):
    def __repr__(self):
        return list.__repr__(self) + "\n# openevent.agent: a typed receipt per file, with candidates when the file does not settle a value: openevent.agent.open_plan(path); damage and recovery: openevent.diagnose(path)"


def formats():
    """The registry's readers and writers: name, role, aliases, extensions, magic bytes and description."""
    return _Formats(_n.formats())


def diagnose(path, **kwargs):
    """The damage a file holds and what can be recovered, as a typed receipt (:func:`event_vision_sdk.agent.diagnose`)."""
    from . import agent
    return agent.diagnose(path, **kwargs)


def _sniff_bin(path, kwargs):
    if "format" in kwargs or not isinstance(path, str) or not path.lower().endswith(".bin"):
        return kwargs
    try:
        size = _os.path.getsize(path)
        with _io.open(path, "rb") as f:
            head = f.read(5 * 4096)
    except OSError:
        return kwargs
    if size == 0 or size % 5 or head[:1] == b"%":
        return kwargs
    import numpy as np
    b = np.frombuffer(head, np.uint8).reshape(-1, 5).astype(np.int64)
    t = ((b[:, 2] & 0x7F) << 16) | (b[:, 3] << 8) | b[:, 4]
    if (b[:, 0] < 34).all() and (b[:, 1] < 34).all() and (np.diff(t) >= 0).all():
        return {**kwargs, "format": "nmnist"}
    return kwargs


from builtins import open as _builtin_open


def _hdf5_library_for(path):
    if _os.environ.get("EVENT_VISION_SDK_HDF5_LIBRARY"):
        return
    try:
        with _builtin_open(path, "rb") as f:
            head = f.read(8)
    except OSError:
        return
    if head != b"\x89HDF\r\n\x1a\n":
        return
    import glob as _glob
    import importlib.util as _iu
    spec = _iu.find_spec("h5py")
    if spec is None or not spec.submodule_search_locations:
        return
    base = list(spec.submodule_search_locations)[0]
    for pat in (_os.path.join(base, "..", "h5py.libs", "libhdf5-*.so*"), _os.path.join(base, ".dylibs", "libhdf5.*.dylib"), _os.path.join(base, "hdf5.dll")):
        hits = sorted(h for h in _glob.glob(pat) if "_hl" not in _os.path.basename(h))
        if hits:
            _os.environ["EVENT_VISION_SDK_HDF5_LIBRARY"] = _os.path.abspath(hits[0])
            return


def open(source=None, *, path=None, **kwargs):
    """Open a file, a ``video:`` clip or a ``camera:``/``replay:`` URI and return a :class:`Recording` (a ``Camera`` for a live source).
    ``path=`` is the same as ``source``; other keywords go to the reader (``format``, ``stream``, ``time_base``, ``chunk_bytes``, ``archive_mode``).
    """
    if path is not None:
        if source is not None:
            raise TypeError("open() takes source or path, not both")
        source = path
    if source is None:
        raise TypeError("open() missing required argument: 'source'")
    uri = _os.fspath(source)
    if isinstance(uri, str) and uri.startswith("video:"):
        return _video.open(uri, **kwargs)
    r = _n._resolve_source(uri)
    scheme = r["scheme"]
    if scheme == "file":
        _hdf5_library_for(r["target"])
        return _n.open(r["target"], **_sniff_bin(r["target"], kwargs))
    if scheme == "video" and r["origin"] == "built-in":
        return _video.open("video:" + r["target"], **kwargs)
    if scheme in ("camera", "genx320") and r["origin"] == "built-in":
        return live.Camera(r["target"], **kwargs)
    if scheme == "replay" and r["origin"] == "built-in":
        return live.replay(_input.replay_path(r["target"]), **kwargs)
    if not r["live"]:
        return _n.open(uri, **kwargs)
    if scheme in ("udp", "tcp", "aestream", "ros2-dvs") and r["origin"] == "built-in":
        raise ReadError(f"{uri}: Python does not stream the network source '{scheme}:'; record it with `openevent capture --source {uri} --out FILE` or view it with `event-vision-sdk-studio --source {uri}`, then open the recording")
    raise ReadError(f"{uri}: the live source '{scheme}:' is listed but cannot be streamed from Python in this build")


from ._show import show, to_frames


def read(path, *, layout="aos", prefetch=0, out=None, **open_kwargs):
    """Read a whole file into an :class:`Events` (``events.ledger`` holds its loss ledger).

    ``open_kwargs`` are those of :func:`open` (``format``, ``stream``, ``time_base``, ``chunk_bytes``).
    ``layout`` is ``"aos"`` (structured array, the default) or ``"soa"`` (columns). NumPy borrows the final owned
    event storage. Whole RAW/DAT structured reads use reusable decoder scratch for batched records; the NumPy views do not copy.
    ``out=`` decodes into a writable ``EVENT_DTYPE`` array the caller owns and returns its first rows
    (:meth:`Recording.read_into`, :class:`Arena`).
    """
    path = _os.fspath(path)
    if out is not None or (isinstance(path, str) and path.startswith("video:")) or _os.path.isdir(path):
        return open(path, **open_kwargs).read(layout=layout, prefetch=prefetch, out=out)
    return _n._read(path, layout=layout, prefetch=prefetch, **_sniff_bin(path, open_kwargs))


def compile_chain(stages, sink, width=1280, height=720):
    return _import_module(".opc_chain", __name__).compile_chain(stages, sink, width=width, height=height)


__all__ = [
    "Arena", "EVENT_DTYPE", "Events", "EventStream", "Filter", "Ledger", "ReadError", "WriteError",
    "Recording", "SparseTensor", "Source", "__version__", "archive", "cert", "decode", "diagnose", "encode", "evidence", "formats", "input", "live", "open", "read",
    "ops", "register_format", "repr", "represent", "show", "simulate", "sources", "to_frames", "write", "write_dat", "write_raw",
]

