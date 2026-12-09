"""Pickleable PyTorch transforms over the SDK's native representations.

``ue.repr.voxel(bins=5)`` is a callable for ``EventDataset(transform=...)``.
Factories accept the keyword parameters of :func:`event_vision_sdk.represent`, including
``geometry``, ``report`` and ``ledger``. Torch is imported only when a transform
runs. Dense tensors alias the owned NumPy representation buffer. Sparse voxel
transforms return coalesced CPU sparse COO tensors; values alias the NumPy values
buffer, while flat indices are expanded to the coordinates required by PyTorch.
"""
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from ._native import _hats, _representation_kinds
from ._native import represent as _represent
from ._native import StackedHistogram as _NativeStacked
from . import receipt as _receipt
from .ops import validate as _validate


def _enforce(contract, kind, events, geometry):
    if contract is not None:
        from . import contracts
        contracts.enforce(contract, "represent", needs=kind, events=events, geometry=geometry)


@dataclass(frozen=True)
class Representation:
    """A representation request, suitable for pickling into DataLoader workers."""

    kind: str
    params: Dict[str, Any]

    def __post_init__(self):
        object.__setattr__(self, "kind", kind(self.kind))
        _check(self.kind, None, self.params)

    def __call__(self, events):
        _check(self.kind, events, self.params)
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorch transforms require torch; pip install 'event-vision-sdk[torch]'") from exc
        if any(k in self.params for k in _EXTRA):
            return _tensor(_EXTRA_KINDS[self.kind](events, **self.params), torch)
        result = _represent(events, self.kind, **self.params)
        if self.params.get("report", False):
            array, report = result
            return _tensor(array, torch), report
        return _tensor(result, torch)


KINDS = _representation_kinds()

_DEFAULTS = {"count_image": dict(polarity="split", window=None),
             "time_surface": {},
             "voxel_grid": dict(bins=5, interp="bilinear", polarity="signed", normalize=None, window=None),
             "event_frame_bins": dict(bins=10, window=None),
             "hats": dict(cell=10, radius=3, delta_t_us=100_000, tau_us=1_000_000.0)}


def _count(events):
    return len(_receipt._times(events))


class StackedHistogram:
    __doc__ = _NativeStacked.__doc__

    def __init__(self, preset="rvt", *, geometry, ledger=None, receipt=None, source=None, offset=None, **params):
        self._h = _NativeStacked(preset, geometry=geometry, ledger=ledger, **params)
        self._mode = None if receipt is None or receipt is False else receipt
        if self._mode is None and (source is not None or offset is not None):
            raise TypeError("source= and offset= describe a receipt; pass receipt=True or receipt='full'")
        if self._mode is not None:
            _receipt._mode(self._mode)
        self._preset, self._geometry, self._params = preset, tuple(geometry), dict(params)
        self._recording = _receipt._recording(source) if self._mode is not None else None
        self._offset = offset
        self._pushed = self._emitted = 0

    def push(self, events):
        """Add a block of events and return the windows it completes; with ``receipt=`` set, returns ``(tensor, receipt)``."""
        out = self._h.push(events)
        self._pushed += _count(events)
        return self._wrap(out, "push")

    def finish(self):
        """Return the remaining windows; with ``receipt=`` set, returns ``(tensor, receipt)``."""
        return self._wrap(self._h.finish(), "finish")

    def _wrap(self, out, call):
        first, self._emitted = self._emitted, self._emitted + out.shape[0]
        if self._mode is None:
            return out
        rec = self._recording
        r = _receipt._for_stacked(out, call=call, mode=self._mode, preset=self._preset, geometry=self._geometry,
                                  params=self._params, report=dict(self._h.report), recording=rec,
                                  offset=self._offset, pushed=self._pushed, first=first, windows=out.shape[0],
                                  ledger=None if rec is None else _receipt._ledger_of(rec))
        return out, r

    @property
    def report(self):
        """Counts of events ``used``, ``out_of_geometry`` and ``outside_window`` so far."""
        return self._h.report

    @property
    def windows(self):
        """The number of windows emitted so far."""
        return self._h.windows

    def __repr__(self):
        return repr(self._h)


def kind(name):
    """The canonical representation name for ``name`` (``"voxel"`` is ``"voxel_grid"``, ``"event_count"`` is ``"count_image"``)."""
    try:
        return KINDS[name]
    except (KeyError, TypeError):
        raise ValueError(f"kind must be one of {', '.join(sorted(set(KINDS.values())))} (old names {', '.join(sorted(k for k in KINDS if k not in KINDS.values()))}), not {name!r}") from None


_EXTRA = ("dtype", "time_scale")
_EXTRA_ALLOWED = {"count_image": ("dtype",), "event_frame_bins": ("dtype",), "voxel_grid": ("time_scale",)}


def _check(kind, events, params):
    given = {k: v for k, v in params.items() if v is not None and k not in _EXTRA}
    _check_extra(kind, params)
    _validate(kind, events, params.get("geometry"), {**_DEFAULTS[kind], **given})


def _check_extra(kind, params):
    for k in _EXTRA:
        if params.get(k) is None:
            continue
        if k not in _EXTRA_ALLOWED.get(kind, ()):
            raise TypeError(f"{kind}() got an unexpected keyword argument '{k}'")
        if k == "dtype":
            np.dtype(params[k])
        elif params[k] not in ("bins_minus_one", "bins"):
            raise ValueError(f"time_scale must be 'bins_minus_one' or 'bins', not {params[k]!r}")
        elif params[k] == "bins" and params.get("interp", "bilinear") != "bilinear":
            raise ValueError("time_scale applies to interp='bilinear' only")
        elif params[k] == "bins" and params.get("sparse"):
            raise ValueError("time_scale='bins' builds a dense voxel; sparse=True is not supported with it")


def _cast(result, dtype):
    if dtype is None:
        return result
    if _is_tensor(result):
        import torch
        return result.to(torch.from_numpy(np.zeros(0, dtype=np.dtype(dtype))).dtype)
    return result.astype(np.dtype(dtype), copy=False)


def _normalize(a, mode):
    if mode is None:
        return a
    if mode == "max_abs":
        m = np.abs(a).max() if a.size else 0
        if m > 0:
            a /= m
        return a
    nz = a != 0
    v = a[nz].astype(np.float64)
    if v.size:
        mean = v.mean()
        std = np.sqrt(max((v * v).mean() - mean * mean, 0.0))
        if std > 0:
            a[nz] = ((v - mean) / std).astype(a.dtype)
    return a


def _factory(kind, params):
    if params.pop("contract", None) is not None:
        raise TypeError(f"{kind}() without events builds a transform and takes no contract")
    return Representation(kind, {k: v for k, v in params.items() if v is not None})


def _tensor(array, torch):
    if isinstance(array, np.ndarray):
        return torch.from_numpy(array)
    # The existing SparseTensor exposes C-order flat uint32 indices. Its native
    # getter creates the NumPy value buffer once; from_numpy retains that buffer.
    values = array.values
    coordinates = np.vstack(np.unravel_index(array.indices, tuple(array.shape)))
    return torch.sparse_coo_tensor(torch.from_numpy(coordinates), torch.from_numpy(values),
                                   tuple(array.shape), is_coalesced=True, check_invariants=True)


def event_count(**params):
    """Old name of ``count_image()``: an event-count transform."""
    return Representation("count_image", params)


def _dlpack_output(output, events):
    if output not in (None, "numpy", "dlpack"):
        raise ValueError(f"output must be 'numpy' or 'dlpack', not {output!r}")
    if output == "dlpack" and _is_tensor(events):
        raise TypeError("output='dlpack' builds from event arrays; a torch tensor result already speaks DLPack")
    return output


def time_surface(events=None, /, **params):
    """Return a time-surface transform; parameters are those of ``represent``. ``output="dlpack"`` returns a
    ``DLPackBuffer`` that owns the tensor (no copy into PyTorch, NumPy, CuPy or JAX)."""
    if events is None:
        return Representation("time_surface", params)
    output = _dlpack_output(params.pop("output", None), events)
    _enforce(params.pop("contract", None), "time_surface", events, params.get("geometry"))
    unknown = [k for k in params if k not in time_surface.keywords + ("geometry",)]
    if unknown:
        raise TypeError(f"time_surface() got an unexpected keyword argument '{unknown[0]}'")
    _validate("time_surface", events, params.get("geometry"), params)
    if _is_tensor(events):
        return _torch_ops().time_surface(events, **params)
    return _represent(events, "time_surface", output=output, **params)


time_surface.keywords = ("polarity", "window", "tau_us", "t_ref", "decay")


def voxel(**params):
    """Old name of ``voxel_grid()``: a voxel transform; ``sparse=True`` produces a sparse COO tensor."""
    return Representation("voxel_grid", params)


def _is_tensor(events):
    kind = type(events)
    return kind.__name__ == "Tensor" and kind.__module__.split(".")[0] == "torch"


def _torch_ops():
    from . import _ops_torch
    return _ops_torch


def count_image(events=None, *, polarity="split", window=None, geometry=None, contract=None, dtype=None, output=None):
    """Events per pixel, ``(2, H, W)`` for ``polarity="split"``. Without ``events`` it returns a transform.
    ``output="dlpack"`` returns a float32 ``DLPackBuffer`` that owns the tensor."""
    if events is None:
        return _factory("count_image", dict(polarity=polarity, window=window, geometry=geometry, contract=contract, dtype=dtype))
    if _dlpack_output(output, events) == "dlpack":
        if dtype is not None and np.dtype(dtype) != np.float32:
            raise ValueError("output='dlpack' exports the float32 tensor; cast after import or leave dtype=None")
        _enforce(contract, "count_image", events, geometry)
        _validate("count_image", events, geometry, dict(polarity=polarity, window=window))
        return _represent(events, "count_image", geometry=geometry, polarity=polarity, window=window, output="dlpack")
    _enforce(contract, "count_image", events, geometry)
    _check_extra("count_image", dict(dtype=dtype))
    _validate("count_image", events, geometry, dict(polarity=polarity, window=window))
    if _is_tensor(events):
        return _cast(_torch_ops().count_image(events, geometry=geometry, polarity=polarity, window=window), dtype)
    return _cast(_represent(events, "count_image", geometry=geometry, polarity=polarity, window=window), dtype)


def voxel_grid(events=None, *, bins=5, interp="bilinear", polarity="signed", normalize=None, window=None, geometry=None, contract=None, time_scale=None, output=None):
    """Voxel grid with ``bins`` time bins. Without ``events`` it returns a transform. ``output="dlpack"`` returns a
    ``DLPackBuffer`` that owns the tensor, for ``torch.from_dlpack`` with no copy."""
    if events is None:
        return _factory("voxel_grid", dict(bins=bins, interp=interp, polarity=polarity, normalize=normalize, window=window, geometry=geometry, contract=contract, time_scale=time_scale))
    if _dlpack_output(output, events) == "dlpack":
        if time_scale == "bins":
            raise ValueError("output='dlpack' exports the native voxel tensor; time_scale='bins' slices a copy")
        _enforce(contract, "voxel_grid", events, geometry)
        _check_extra("voxel_grid", dict(time_scale=time_scale, interp=interp))
        _validate("voxel_grid", events, geometry, dict(bins=bins, interp=interp, polarity=polarity, normalize=normalize, window=window))
        return _represent(events, "voxel_grid", geometry=geometry, bins=bins, interp=interp, polarity=polarity, normalize=normalize, window=window, output="dlpack")
    _enforce(contract, "voxel_grid", events, geometry)
    _check_extra("voxel_grid", dict(time_scale=time_scale, interp=interp))
    _validate("voxel_grid", events, geometry, dict(bins=bins, interp=interp, polarity=polarity, normalize=normalize, window=window))
    if time_scale == "bins":
        full = voxel_grid(events, bins=bins + 1, interp=interp, polarity=polarity, window=window, geometry=geometry)
        if _is_tensor(full):
            out = full[..., :bins, :, :].contiguous()
            if normalize is None:
                return out
            import torch
            return torch.from_numpy(_normalize(out.cpu().numpy(), normalize)).to(out.device)
        return _normalize(np.ascontiguousarray(full[..., :bins, :, :]), normalize)
    if _is_tensor(events):
        return _torch_ops().voxel_grid(events, geometry=geometry, bins=bins, interp=interp, polarity=polarity, normalize=normalize, window=window)
    return _represent(events, "voxel_grid", geometry=geometry, bins=bins, interp=interp, polarity=polarity, normalize=normalize, window=window)


def event_frame_bins(events=None, *, bins=10, window=None, geometry=None, contract=None, dtype=None):
    """Event frames in ``bins`` time bins, ``(bins, 2, H, W)``. Without ``events`` it returns a transform."""
    if events is None:
        return _factory("event_frame_bins", dict(bins=bins, window=window, geometry=geometry, contract=contract, dtype=dtype))
    _enforce(contract, "event_frame_bins", events, geometry)
    _check_extra("event_frame_bins", dict(dtype=dtype))
    _validate("event_frame_bins", events, geometry, dict(bins=bins, window=window))
    if _is_tensor(events):
        return _cast(_torch_ops().event_frame_bins(events, geometry=geometry, bins=bins, window=window), dtype)
    return _cast(_represent(events, "event_frame_bins", geometry=geometry, bins=bins, window=window), dtype)


def hats(events=None, *, cell=10, radius=3, delta_t_us=100_000, tau_us=1_000_000.0, geometry=None, contract=None):
    """Histograms of averaged time surfaces (Sironi et al., CVPR 2018). Without ``events`` it returns a transform."""
    if events is None:
        return _factory("hats", dict(cell=cell, radius=radius, delta_t_us=delta_t_us, tau_us=tau_us, geometry=geometry, contract=contract))
    _enforce(contract, "hats", events, geometry)
    _validate("hats", events, geometry, dict(cell=cell, radius=radius, delta_t_us=delta_t_us, tau_us=tau_us))
    if _is_tensor(events):
        return _torch_ops().hats(events, geometry=geometry, cell=cell, radius=radius, delta_t_us=delta_t_us, tau_us=tau_us)
    return _hats(events, geometry=geometry, cell=cell, radius=radius, delta_t_us=delta_t_us, tau_us=float(tau_us))


_EXTRA_KINDS = {"count_image": count_image, "event_frame_bins": event_frame_bins, "voxel_grid": voxel_grid}


@dataclass(frozen=True)
class Frames:
    window_us: int
    start: str = "first"
    include_incomplete: bool = False
    geometry: Any = None
    dtype: Any = None

    def __call__(self, events):
        import torch
        return torch.from_numpy(frames(events, window_us=self.window_us, start=self.start, include_incomplete=self.include_incomplete,
                                       geometry=self.geometry, dtype=self.dtype))


def _xypt(events):
    from ._native import Events
    if isinstance(events, Events):
        geometry = None if events.geometry is None else tuple(events.geometry)
        records = events.records if events.layout == "aos" else events.as_aos().records
        return records["x"], records["y"], records["p"], records["t"], geometry
    records = np.asarray(events)
    if records.dtype.names is None or any(f not in records.dtype.names for f in "xypt"):
        raise TypeError("frames() takes Events or a structured array with x, y, p and t fields")
    return records["x"], records["y"], records["p"], records["t"], None


def frames(events=None, *, window_us, start="first", include_incomplete=False, geometry=None, dtype=None):
    window_us = int(window_us)
    if window_us <= 0:
        raise ValueError(f"window_us must be positive, not {window_us}")
    if start not in ("first", "zero"):
        raise ValueError(f"start must be 'first' or 'zero', not {start!r}")
    out_dtype = np.dtype(np.float32 if dtype is None else dtype)
    if events is None:
        return Frames(window_us, start, bool(include_incomplete), None if geometry is None else tuple(geometry), dtype)
    x, y, p, t, own = _xypt(events)
    if geometry is not None and own is not None and tuple(geometry) != own:
        raise ValueError(f"geometry {tuple(geometry)} differs from the events' {own}")
    geometry = own if geometry is None else geometry
    if geometry is None:
        raise ValueError("frames() needs geometry=(width, height) for events that carry none")
    w, h = int(geometry[0]), int(geometry[1])
    if len(t) == 0:
        return np.zeros((0, 2, h, w), out_dtype)
    t = t.astype(np.int64, copy=False)
    t0 = int(t[0]) if start == "first" else 0
    span = int(t[-1]) - t0
    n = max(-(-span // window_us) if include_incomplete else span // window_us, 1)
    rel = t - t0
    index = rel // window_us
    keep = (rel >= 0) & (index < n) & (x < w) & (y < h)
    flat = ((index[keep] * 2 + (p[keep] > 0)) * h + y[keep].astype(np.int64)) * w + x[keep]
    return np.bincount(flat, minlength=n * 2 * h * w).reshape(n, 2, h, w).astype(out_dtype, copy=False)


__all__ = ["KINDS", "Frames", "Representation", "StackedHistogram", "count_image", "kind", "event_count", "event_frame_bins", "frames", "hats", "time_surface", "voxel", "voxel_grid"]
