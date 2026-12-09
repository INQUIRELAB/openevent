import inspect
import math
import numbers
import operator

import numpy as np

from . import _native as _n

STUDIO_WINDOW = {"period": 1_000_000, "history": 10, "k": 50_000, "dt_min": 5_000, "dt_max": 50_000}
I64 = (-(1 << 63), (1 << 63) - 1)
U16, U32, U64 = (0, (1 << 16) - 1), (0, (1 << 32) - 1), (0, (1 << 64) - 1)


def _is_tensor(events):
    kind = type(events)
    return kind.__name__ == "Tensor" and kind.__module__.split(".")[0] == "torch"


def _torch():
    from . import _ops_torch
    return _ops_torch


def _run(name, events, geometry, **params):
    validate(name, events, geometry, params)
    if _is_tensor(events):
        return getattr(_torch(), name)(events, geometry=geometry, **params)
    return _n._op(events, name, geometry=geometry, **params)


def _number(op, name, v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
        raise TypeError(f"{op}: {name} must be a number, not {type(v).__name__} {v!r}")


def _int(op, name, v, lo, hi):
    _number(op, name, v)
    try:
        v = operator.index(v)
    except TypeError:
        raise ValueError(f"{op}: {name} must be an integer from {lo} to {hi}, not {v!r}") from None
    if not lo <= v <= hi:
        raise ValueError(f"{op}: {name} must be an integer from {lo} to {hi}, not {v}")
    return v


def _choice(op, name, v, allowed):
    if not isinstance(v, str) or v not in allowed:
        raise ValueError(f"{op}: {name} must be one of {', '.join(repr(a) for a in allowed)}, not {v!r}")


def _real(op, name, v, lo, hi=math.inf, lo_open=False):
    _number(op, name, v)
    f = float(v)
    if not (math.isfinite(f) and (f > lo if lo_open else f >= lo) and f <= hi):
        raise ValueError(f"{op}: {name} must be finite and {'>' if lo_open else '>='} {lo}{f' and <= {hi}' if hi != math.inf else ''}, not {v!r}")


def _window(op, w):
    if w is None:
        return
    if not isinstance(w, tuple) or len(w) != 2:
        raise ValueError(f"{op}: window must be a (t0, t1) tuple, not {w!r}")
    t0, t1 = (_int(op, k, v, *I64) for k, v in zip(("window t0", "window t1"), w))
    if t1 <= t0:
        raise ValueError(f"{op}: window needs t1 > t0, got {w}")


def _adaptive(op, window):
    if window is None:
        return
    if not isinstance(window, dict):
        _int(op, "window", window, *U32)
        return
    unknown = [k for k in window if k not in STUDIO_WINDOW]
    if unknown:
        raise TypeError(f"{op}: window has an unknown key {unknown[0]!r} (allowed: {', '.join(STUDIO_WINDOW)})")
    a = {**STUDIO_WINDOW, **{k: _int(op, f"window {k}", v, *U32) for k, v in window.items()}}
    if a["period"] < 1 or a["k"] < 1:
        raise ValueError(f"{op}: window period and k must be at least 1, got period={a['period']} k={a['k']}")
    if not 1 <= a["history"] <= 16:
        raise ValueError(f"{op}: window history must be from 1 to 16, not {a['history']}")
    if a["dt_min"] > a["dt_max"]:
        raise ValueError(f"{op}: window dt_min {a['dt_min']} exceeds dt_max {a['dt_max']}")


def _params(op, p):
    if op == "crop":
        for k in ("x", "y"):
            _int(op, k, p[k], *U16)
        for k in ("width", "height"):
            _int(op, k, p[k], 1, U16[1])
    elif op == "time_window":
        bounds = [_int(op, k, p[k], *I64) for k in ("t0", "t1") if p.get(k) is not None]
        if len(bounds) == 2 and bounds[1] <= bounds[0]:
            raise ValueError(f"time_window needs t1 > t0, got t0={bounds[0]} t1={bounds[1]}")
    elif op == "time_shift":
        _int(op, "dt", p["dt"], *I64)
    elif op == "downsample_xy":
        _int(op, "factor", p["factor"], 1, U16[1])
    elif op in ("polarity_select", "merge_polarity"):
        _int(op, "polarity" if op == "polarity_select" else "value", p["polarity" if op == "polarity_select" else "value"], 0, 1)
    elif op == "hot_pixel_remove":
        _int(op, "max_count", p["max_count"], *U64)
    elif op == "denoise_neighbour":
        _choice(op, "neighbourhood", p["neighbourhood"], ("block", "cross", "8", "4"))
        _int(op, "min_support", p["min_support"], 1, 8 if p["neighbourhood"] in ("block", "8") else 4)
        _adaptive(op, p["window"])
    elif op == "refractory":
        _int(op, "period_us", p["period_us"], 0, I64[1])
    elif op == "random_drop":
        _real(op, "p", p["p"], 0.0, 1.0)
        _int(op, "seed", p["seed"], *U64)
    elif op in ("count_image", "voxel_grid", "time_surface", "event_frame_bins"):
        _window(op, p.get("window"))
        if op in ("voxel_grid", "event_frame_bins"):
            _int(op, "bins", p["bins"], 1, U16[1])
        if op == "count_image":
            _choice(op, "polarity", p["polarity"], ("split", "signed", "merged"))
        elif op == "voxel_grid":
            _choice(op, "polarity", p["polarity"], ("split", "signed", "merged"))
            _choice(op, "interp", p["interp"], ("bilinear", "nearest"))
            if p["normalize"] is not None:
                _choice(op, "normalize", p["normalize"], ("none", "mean_std", "max_abs"))
        elif op == "time_surface":
            _choice(op, "polarity", p.get("polarity", "split"), ("split", "merged"))
            _real(op, "tau_us", p.get("tau_us", 30_000.0), 2.2250738585072014e-308)
            if p.get("t_ref") is not None and p.get("t_ref") != "last":
                _int(op, "t_ref", p["t_ref"], *I64)
            _choice(op, "decay", p.get("decay", "exp"), ("exp", "exponential", "linear"))
    elif op == "hats":
        _int(op, "cell", p["cell"], 1, U16[1])
        _int(op, "radius", p["radius"], *U16)
        _int(op, "delta_t_us", p["delta_t_us"], 0, I64[1])
        _real(op, "tau_us", p["tau_us"], 0.0, lo_open=True)


def _geometry(op, geometry):
    if geometry is None:
        return None
    if isinstance(geometry, (str, bytes)) or not hasattr(geometry, "__len__") or len(geometry) != 2:
        raise TypeError(f"{op}: geometry must be a (width, height) pair of integers, not {geometry!r}")
    return tuple(_int(op, f"geometry {k}", v, *U16) for k, v in zip(("width", "height"), geometry))


def validate(op, events, geometry, params):
    _params(op, params)
    geometry = _geometry(op, geometry)
    if _is_tensor(events):
        _torch().check(events, geometry)
    elif geometry is not None and isinstance(events, _n.Events) and geometry != tuple(events.geometry):
        raise ValueError(f"geometry {geometry} differs from the events' {tuple(events.geometry)}")


def crop(events, *, x, y, width, height, geometry=None):
    """Keep the ``width`` x ``height`` box at ``(x, y)`` and move its corner to ``(0, 0)``; the geometry becomes ``(width, height)``."""
    return _run("crop", events, geometry, x=x, y=y, width=width, height=height)


def flip_x(events, *, geometry=None):
    """Mirror x within the geometry."""
    return _run("flip_x", events, geometry)


def flip_y(events, *, geometry=None):
    """Mirror y within the geometry."""
    return _run("flip_y", events, geometry)


def transpose(events, *, geometry=None):
    """Swap x and y; the geometry becomes ``(height, width)``."""
    return _run("transpose", events, geometry)


def time_window(events, *, t0=None, t1=None, geometry=None):
    """Keep events with ``t0 <= t < t1``; either bound may be ``None``."""
    return _run("time_window", events, geometry, t0=t0, t1=t1)


def time_shift(events, *, dt, geometry=None):
    """Add ``dt`` to every timestamp; ``ValueError`` on overflow."""
    return _run("time_shift", events, geometry, dt=dt)


def downsample_xy(events, *, factor, geometry=None):
    """Divide x and y by ``factor``, rounding down."""
    return _run("downsample_xy", events, geometry, factor=factor)


def polarity_select(events, *, polarity, geometry=None):
    """Keep events of polarity 0 or 1."""
    return _run("polarity_select", events, geometry, polarity=polarity)


def merge_polarity(events, *, value=0, geometry=None):
    """Set every polarity to ``value``."""
    return _run("merge_polarity", events, geometry, value=value)


def hot_pixel_remove(events, *, max_count, geometry=None):
    """Drop the events of pixels that fired more than ``max_count`` times."""
    return _run("hot_pixel_remove", events, geometry, max_count=max_count)


def denoise_neighbour(events, *, mask=None, neighbourhood="block", min_support=1, window=None, geometry=None):
    """Studio's noise filter: keep an event when at least ``min_support`` neighbours (``block`` or ``cross``) fired within ``window``;
    ``mask`` is the hot-pixel mask.
    """
    window = dict(STUDIO_WINDOW) if window is None else window
    return _run("denoise_neighbour", events, geometry, mask=mask, neighbourhood=neighbourhood, min_support=min_support, window=window)


def refractory(events, *, period_us, geometry=None):
    """Drop an event that comes within ``period_us`` of the previous event at the same pixel."""
    return _run("refractory", events, geometry, period_us=period_us)


def random_drop(events, *, p, seed=0, geometry=None):
    """Drop each event with probability ``p``; the same ``seed`` drops the same events on every device."""
    return _run("random_drop", events, geometry, p=p, seed=seed)


def sort_by_time(events, *, geometry=None):
    """Put the events in timestamp order."""
    return _run("sort_by_time", events, geometry)


def _same(geometry, **params):
    return geometry


crop.geometry_after = lambda geometry, **p: (p["width"], p["height"])
transpose.geometry_after = lambda geometry, **p: None if geometry is None else (geometry[1], geometry[0])
downsample_xy.geometry_after = lambda geometry, **p: None if geometry is None else (-(-geometry[0] // p["factor"]), -(-geometry[1] // p["factor"]))

OPS = (crop, flip_x, flip_y, transpose, time_window, time_shift, downsample_xy, polarity_select, merge_polarity,
       hot_pixel_remove, denoise_neighbour, refractory, random_drop, sort_by_time)
for _op in OPS:
    if not hasattr(_op, "geometry_after"):
        _op.geometry_after = _same


def to_torch(events, *, device=None):
    """Events as an ``(N, 4)`` int64 tensor of ``t, x, y, p`` on ``device``."""
    import torch
    cols = np.stack([np.asarray(events[k], dtype=np.int64) for k in ("t", "x", "y", "p")], axis=1)
    return torch.from_numpy(cols).to(device) if device is not None else torch.from_numpy(cols)


def from_torch(tensor, *, geometry):
    """An ``(N, 4)`` ``t, x, y, p`` tensor as :class:`Events` with ``geometry``."""
    a = tensor.detach().to("cpu").numpy()
    return _n.Events.from_arrays(a[:, 1], a[:, 2], a[:, 3], a[:, 0], geometry=tuple(geometry))


class Chain:
    """Steps that run left to right, each an op or an ``(op, params)`` pair; keywords are checked when it is built and a representation can only be last.
    """
    def __init__(self, steps):
        self.steps = []
        for step in steps:
            fn, params = (step, {}) if callable(step) else step
            if not callable(fn) or not isinstance(params, dict):
                raise TypeError("a chain step is an op, or an (op, params) pair with a dict of keyword parameters")
            try:
                inspect.signature(fn).bind(None, **params)
            except TypeError as error:
                raise TypeError(f"{getattr(fn, '__name__', fn)}: {error}") from None
            unknown = [k for k in params if k not in getattr(fn, "keywords", params)]
            if unknown:
                raise TypeError(f"{fn.__name__}() got an unexpected keyword argument '{unknown[0]}'")
            if "geometry" in params:
                raise TypeError("geometry belongs to the chain call, not to a step")
            self.steps.append((fn, params))
        if not self.steps:
            raise ValueError("a chain needs at least one step")

    def __call__(self, events, *, geometry=None):
        tensor = _is_tensor(events)
        g = tuple(geometry) if geometry is not None else (None if tensor else tuple(events.geometry))
        for i, (fn, params) in enumerate(self.steps):
            events = fn(events, geometry=g, **params)
            after = getattr(fn, "geometry_after", None)
            if after is None:
                if i != len(self.steps) - 1:
                    raise TypeError(f"{fn.__name__} returns an array, so it must be the last step")
                break
            g = after(g, **params) if tensor else tuple(events.geometry)
        return events

    def __repr__(self):
        return "chain([" + ", ".join(f"{fn.__name__}({', '.join(f'{k}={v!r}' for k, v in p.items())})" for fn, p in self.steps) + "])"


def chain(steps):
    """Build a :class:`Chain` from ``steps``."""
    return Chain(steps)


__all__ = [f.__name__ for f in OPS] + ["Chain", "chain", "from_torch", "to_torch", "STUDIO_WINDOW"]
