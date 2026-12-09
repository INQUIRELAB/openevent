import hashlib as _hashlib
import importlib.metadata as _metadata
import json as _json
import os as _os
import warnings as _warnings
from collections import abc as _abc
from dataclasses import dataclass as _dataclass
from dataclasses import field as _field

import numpy as _np

from . import _native as _n

__all__ = ["ContractMismatchError", "Input", "Window", "register", "replay_path", "representation", "representations"]


class ContractMismatchError(ValueError):
    """Two input descriptions disagree: ``key`` names the first differing setting, ``expected`` and ``found`` its two values."""

    def __init__(self, key, expected, found, context=""):
        super().__init__(key, expected, found, context)
        self.key, self.expected, self.found, self.context = key, expected, found, context

    def __str__(self):
        head = f"{self.context}; " if self.context else ""
        return f"{head}input description mismatch at {self.key!r}: expected {self.expected!r}, found {self.found!r}"


_ABSENT = "<absent>"


def _first_difference(mine, theirs, prefix=""):
    for k in sorted(set(mine) | set(theirs), key=str):
        a, b = mine.get(k, _ABSENT), theirs.get(k, _ABSENT)
        if isinstance(a, dict) and isinstance(b, dict):
            found = _first_difference(a, b, f"{prefix}{k}.")
            if found is not None:
                return found
        elif a != b:
            return f"{prefix}{k}", a, b
    return None

NATIVE = "stacked_histogram"


class _Registry(_abc.MutableMapping):
    def __init__(self, group, fold=str, build=lambda name, value: value):
        self.group, self.fold, self.build = group, fold, build
        self.held, self.origins, self.found = {}, {}, None

    def _scan(self):
        if self.found is None:
            found = {}
            for dist in _metadata.distributions():
                for ep in dist.entry_points:
                    if ep.group == self.group:
                        found.setdefault(self.fold(ep.name), {}).setdefault(dist.metadata["Name"], (ep, dist.version))
            self.found = found
        return self.found

    def _load(self, name):
        owners = self._scan()[name]
        if len(owners) > 1:
            raise ValueError(f"{self.group}: {name!r} is provided by more than one package: {sorted(owners)}")
        (package, (ep, version)), = owners.items()
        try:
            value = self.build(name, ep.load())
        except Exception as e:
            raise ValueError(f"{self.group}: {name!r} from package {package} {version} failed to load: {e}") from e
        self.held[name] = value
        self.origins[name] = {"package": package, "version": version}
        return value

    def __getitem__(self, name):
        if name in self.held:
            return self.held[name]
        if name not in self._scan():
            raise KeyError(name)
        return self._load(name)

    def __setitem__(self, name, value):
        self.origins.pop(name, None)
        self.held[name] = value

    def __delitem__(self, name):
        self.origins.pop(name, None)
        del self.held[name]

    def __iter__(self):
        for name in list(self._scan()):
            if name not in self.held:
                try:
                    self._load(name)
                except ValueError as e:
                    _warnings.warn(str(e))
        return iter(list(self.held))

    def __len__(self):
        return sum(1 for _ in self)


_REPRESENTATIONS = _Registry("event_vision_sdk.representations")
_DATASETS = _Registry("event_vision_sdk.datasets", str.lower, lambda name, made: register(name, **(made() if callable(made) else made)))
_ANCHORS = ("label", "grid", "rvt")


def representation(name):
    def add(fn):
        _REPRESENTATIONS[name] = fn
        return fn
    return add


def representations():
    return sorted({NATIVE, *_REPRESENTATIONS})


def _fields(events):
    if hasattr(events, "t"):
        return events.x, events.y, events.p, events.t
    if isinstance(events, tuple):
        return events[:4]
    return events["x"], events["y"], events["p"], events["t"]


def _tensors(events, device):
    import torch
    out = []
    for c in _fields(events):
        c = c if torch.is_tensor(c) else torch.from_numpy(_np.array(c, _np.int64))
        out.append(c.to(device).long())
    return out


@_dataclass(frozen=True)
class Window:
    tensor: object
    start: int
    end: int
    geometry: tuple
    reset: bool
    sequence: object = None
    targets: tuple = ()


class Input:
    def __init__(self, representation=NATIVE, window_us=50_000, downsample=1, anchor="label", **params):
        if representation != NATIVE and representation not in _REPRESENTATIONS:
            raise ValueError(f"unknown representation {representation!r}; registered: {representations()}")
        self.representation, self.window_us, self.downsample = representation, int(window_us), int(downsample)
        if self.window_us <= 0 or self.downsample < 1:
            raise ValueError(f"window_us and downsample must be positive, not {window_us} and {downsample}")
        if anchor not in _ANCHORS:
            raise ValueError(f"anchor must be one of {_ANCHORS}, not {anchor!r}")
        self.anchor = anchor
        self.params = {"preset": "rvt", "bins": 10, **params} if representation == NATIVE else dict(params)
        self._shape = None

    @property
    def native(self):
        return self.representation == NATIVE

    def _probe(self):
        if self._shape is None:
            if self.native:
                self._shape = 2 * int(self.params["bins"]), _np.dtype(_np.uint8)
            else:
                import torch
                one = torch.zeros(1, dtype=torch.int64)
                out = _REPRESENTATIONS[self.representation](one, one, one, one, 0, self.window_us, 2, 2, **self.params)
                self._shape = int(out.shape[0]), out.cpu().numpy().dtype
        return self._shape

    @property
    def channels(self):
        return self._probe()[0]

    @property
    def dtype(self):
        return self._probe()[1]

    def output(self, geometry):
        return tuple(-(-int(v) // self.downsample) for v in geometry)

    def builder(self, geometry, ends=None, device="cpu"):
        if self.native:
            return _Native(self, geometry, ends)
        return _Registered(self, geometry, ends, device)

    def reader(self, rec, ends, geometry=None):
        if not self.native or (geometry is not None and tuple(geometry) != tuple(rec.geometry)):
            return _Reader(rec, self.builder(geometry or rec.geometry, ends))
        rest = {k: v for k, v in self.params.items() if k != "preset"}
        kw = dict(ends=ends, dt_us=self.window_us, downsample=self.downsample, **rest)
        if rec.path.endswith((".h5", ".hdf5")):
            try:
                return _n.WindowReader(rec, self.params["preset"], select=True, **kw)
            except (ValueError, _n.ReadError):
                pass
        return _n.WindowReader(rec, self.params["preset"], **kw)

    def holds(self, end, times):
        last = end if self.params.get("preset") == "rvt_2024" else end - 1
        return _np.searchsorted(times, last, "right") > _np.searchsorted(times, last - self.window_us, "right")

    def _per_label(self):
        if self.anchor != "label":
            raise ValueError(f"{self}: a dataset item is one window per label, which needs anchor='label'; anchor={self.anchor!r} reads through windows()")

    def plan(self, times, first=None):
        times = _np.asarray(times, _np.int64)
        L, out = self.window_us, []
        if self.anchor == "grid":
            base, closed, used = int(first) // L * L, self.params.get("preset") == "rvt_2024", 0
            for k in range(max(int(times[-1]) - base, 0) // L + 1):
                end = base + (k + 1) * L - closed
                upto = int(_np.searchsorted(times, end, "right")) if self.holds(end, times) else used
                out.append((end, range(used, upto)))
                used = upto
        elif self.anchor == "rvt":
            return _rvt_plan(times, L)
        else:
            for k, t in enumerate(times):
                if k:
                    last = int(times[k - 1])
                    out += [(last + L * j, range(0)) for j in range(1, (int(t) - last + L // 2) // L)]
                out.append((int(t), range(k, k + 1)))
        return out

    def scored(self, times):
        return sum(1 for _, held in self.plan(times) if held) if self.anchor == "rvt" else len(times)

    def labelled(self, blocks, geometry, times, targets, sequence=None):
        if self.anchor == "grid":
            return self.windows(blocks, geometry, at=times, targets=targets, sequence=sequence, in_order=True)
        plan = self.plan(times)
        return self.windows(blocks, geometry, ends=[e for e, _ in plan], targets=[targets[held[0]] if held else None for _, held in plan], sequence=sequence)

    def windows(self, blocks, geometry, *, ends=None, at=None, targets=None, origin=None, sequence=None, in_order=False, device="cpu"):
        out = self.output(geometry)
        ends = None if ends is None else _np.asarray(ends, _np.int64)
        hist = self.builder(geometry, ends, device)
        closed = self.params.get("preset") == "rvt_2024"
        drop = in_order and self.params.get("preset") == "rvt"
        k, t0, top, used = 0, None, None, 0

        def cut(part):
            nonlocal k, used
            for tensor in part:
                end = int(ends[k]) if ends is not None else (t0 or 0) + (k + 1) * self.window_us - closed
                labels = ()
                if targets is not None and at is None:
                    labels = () if targets[k] is None else (targets[k],)
                elif targets is not None and self.holds(end, at):
                    upto = int(_np.searchsorted(at, end, "right"))
                    labels, used = tuple(targets[used:upto]), upto
                yield Window(tensor, end - self.window_us, end, out, k == 0, sequence, labels)
                k += 1

        for blk in blocks:
            if ends is None or drop:
                x, y, p, t = _fields(blk)
                t = _np.asarray(t)
                if not len(t):
                    continue
                if drop:
                    run = _np.maximum.accumulate(t if top is None else _np.maximum(t, top))
                    top = run[-1]
                    keep = t >= run
                    if not keep.all():
                        x, y, p, t = (_np.asarray(a)[keep] for a in (x, y, p, t))
                if t0 is None:
                    t0 = (int(t[0]) // self.window_us * self.window_us if origin is None else int(origin)) if ends is None else 0
                blk = (x, y, p, t - t0) if t0 else (x, y, p, t)
            yield from cut(hist.iter_push(blk))
            if ends is not None and k >= len(ends):
                break
        else:
            yield from cut(hist.iter_finish())
        if at is not None and targets is not None and used < len(at):
            last = int(at[-1])
            yield Window(None, last - self.window_us, last, out, k == 0, sequence, tuple(targets[used:]))

    def sample(self, events, geometry, sequence=None, target=None):
        x, y, p, t = _tensors(events, "cpu")
        end = int(t.max()) + 1 if t.numel() else 1
        cols = (x.numpy(), y.numpy(), p.numpy(), t.numpy())
        return next(self.windows([cols], geometry, ends=[end], targets=None if target is None else [target], sequence=sequence))

    def whole(self, events, geometry):
        return self.sample(events, geometry).tensor

    def cache_key(self):
        if self.native:
            extra = {k: v for k, v in self.params.items() if k not in ("preset", "bins")}
            return [self.params["preset"], self.window_us, self.params["bins"], self.downsample] + ([sorted(extra.items())] if extra else [])
        origin = _REPRESENTATIONS.origins.get(self.representation)
        return [self.representation, self.window_us, sorted(self.params.items()), self.downsample] + ([origin["version"]] if origin else [])

    def to_dict(self):
        return {"representation": self.representation, "window_us": self.window_us, "downsample": self.downsample, "anchor": self.anchor, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, d):
        return cls(d["representation"], d["window_us"], d["downsample"], d.get("anchor", "label"), **d["params"])

    def matches(self, other, reads_stream=False):
        mine, theirs = self.to_dict(), other.to_dict()
        if reads_stream:
            mine["downsample"], mine["anchor"] = theirs["downsample"], theirs["anchor"]
        return mine == theirs

    def require(self, other, reads_stream=False, context=""):
        """Raise :class:`ContractMismatchError` naming the first setting where ``other`` differs from this description."""
        mine, theirs = self.to_dict(), other.to_dict()
        if reads_stream:
            mine["downsample"], mine["anchor"] = theirs["downsample"], theirs["anchor"]
        found = _first_difference(mine, theirs)
        if found is not None:
            raise ContractMismatchError(*found, context=context)
        return self

    def save(self, checkpoint, **meta):
        path = _os.fspath(checkpoint) + ".input.json"
        packages = {}
        for kind, registry, name in (("representation", _REPRESENTATIONS, self.representation), ("dataset", _DATASETS, str(meta.get("dataset")).lower())):
            if name in registry.origins:
                packages[kind] = {"name": name, **registry.origins[name]}
        with open(path, "w") as f:
            _json.dump({"input": self.to_dict(), **({"packages": packages} if packages else {}), **meta}, f, indent=1)
        return path

    def __repr__(self):
        return f"Input({self.representation!r}, window_us={self.window_us}, downsample={self.downsample}, anchor={self.anchor!r}, {self.params})"


def _rvt_plan(times, L):
    frame_us = 100_000
    gap = float(_np.median(_np.diff(times))) if len(times) > 1 else frame_us
    base = 250_000 if gap > frame_us else int(round(frame_us / gap) * gap)
    per_frame = frame_us // L
    i = int(_np.searchsorted(times, frame_us, "left"))
    if i >= len(times):
        return []
    kept, between = [i], []
    for j in range(i + 1, len(times)):
        step = int(times[j]) - int(times[kept[-1]])
        count = round(step / base)
        if count > 0 and abs(step - count * base) <= 2000:
            kept.append(j)
            between.append(count * per_frame)
    ends = list(reversed(range(int(times[kept[0]]), 0, -L)))[1:-1]
    for n, a, b in zip(between, kept[:-1], kept[1:]):
        ends += _np.asarray(_np.linspace(int(times[a]), int(times[b]), n + 1), _np.int64).tolist()[:-1]
    ends.append(int(times[kept[-1]]))
    owner = {int(times[k]): k for k in kept}
    return [(e, range(owner[e], owner[e] + 1) if e in owner else range(0)) for e in ends]


def settings(input=None, window_us=None, bins=None, preset=None, downsample=None, anchor="label"):
    named = [k for k, v in (("window_us", window_us), ("bins", bins), ("preset", preset), ("downsample", downsample)) if v is not None]
    if input is None:
        return Input(window_us=50_000 if window_us is None else window_us, downsample=1 if downsample is None else downsample, anchor=anchor,
                     preset="rvt" if preset is None else preset, bins=10 if bins is None else bins)
    if named:
        raise ValueError(f"pass input= or {'/'.join(named)}=, not both")
    return input


def _missing(kind, need):
    return f"saved with {kind} {need['name']!r} from package {need['package']} {need['version']}, which is not installed; install that package"


def _check_packages(path, packages):
    for kind, need in packages.items():
        try:
            have = _metadata.version(need["package"])
        except _metadata.PackageNotFoundError:
            if kind == "representation":
                raise ValueError(f"{path}: {_missing(kind, need)}") from None
            continue
        if have != need["version"]:
            _warnings.warn(f"{path}: saved with package {need['package']} {need['version']}, this environment has {have}; results may differ")


def read_settings(checkpoint):
    path = _os.path.expanduser(_os.fspath(checkpoint)) + ".input.json"
    if not _os.path.isfile(path):
        raise FileNotFoundError(f"{path}: no input settings beside this checkpoint; train it with openevent.models.experiment or save them with Input.save")
    with open(path) as f:
        meta = _json.load(f)
    _check_packages(path, meta.get("packages", {}))
    return Input.from_dict(meta["input"]), meta


class _Native:
    def __init__(self, input, geometry, ends):
        self.f, self.source = input.downsample, tuple(geometry)
        rest = {k: v for k, v in input.params.items() if k != "preset"}
        self.hist = _n.StackedHistogram(input.params["preset"], geometry=input.output(geometry), dt_us=input.window_us, ends=ends, **rest)

    def push(self, events):
        if self.f == 1 and tuple(getattr(events, "geometry", self.source)) == self.source:
            return self.hist.push(events)
        x, y, p, t = _fields(events)
        return self.hist.push((x // self.f, y // self.f, p, t))

    def finish(self):
        return self.hist.finish()

    def iter_push(self, events):
        import torch
        return map(torch.from_numpy, self.push(events))

    def iter_finish(self):
        import torch
        return map(torch.from_numpy, self.finish())


class _Registered:
    def __init__(self, input, geometry, ends, device):
        self.input, self.device = input, device
        self.fn = _REPRESENTATIONS[input.representation]
        self.w, self.h = input.output(geometry)
        self.L, self.f = input.window_us, input.downsample
        self.ends = None if ends is None else [int(e) for e in ends]
        self.k, self.top, self.cols = 0, None, None

    def _end(self):
        return self.ends[self.k] if self.ends is not None else (self.k + 1) * self.L

    def _open(self):
        return self.ends is None or self.k < len(self.ends)

    def _add(self, events):
        import torch
        x, y, p, t = _tensors(events, self.device)
        if self.f > 1:
            x, y = x // self.f, y // self.f
        keep = (x < self.w) & (y < self.h)
        new = [x[keep], y[keep], (p[keep] > 0).long(), t[keep]]
        if self.cols is not None and self._open():
            lo = int(torch.searchsorted(self.cols[3], self._end() - self.L))
            new = [torch.cat([c[lo:], n]) for c, n in zip(self.cols, new)]
        if new[3].numel() > 1 and bool((new[3][1:] < new[3][:-1]).any()):
            order = torch.argsort(new[3], stable=True)
            new = [c[order] for c in new]
        self.cols = new
        if t.numel():
            top = int(t.max())
            self.top = top if self.top is None else max(self.top, top)

    def _cut(self):
        import torch
        end, start = self._end(), self._end() - self.L
        if self.cols is None:
            self.cols = [torch.zeros(0, dtype=torch.int64, device=self.device) for _ in range(4)]
        x, y, p, t = self.cols
        a, b = int(torch.searchsorted(t, start)), int(torch.searchsorted(t, end))
        self.k += 1
        return self.fn(x[a:b], y[a:b], p[a:b], t[a:b], start, end, self.h, self.w, **self.input.params)

    def iter_push(self, events):
        self._add(events)
        while self._open() and self.top is not None and self.top >= self._end():
            yield self._cut()

    def iter_finish(self):
        while self.k < (len(self.ends) if self.ends is not None else (0 if self.top is None else self.top // self.L + 1)):
            yield self._cut()

    def _stack(self, out):
        import torch
        if not out:
            return _np.empty((0, self.input.channels, self.h, self.w), self.input.dtype)
        return torch.stack(out).cpu().numpy()

    def push(self, events):
        return self._stack(list(self.iter_push(events)))

    def finish(self):
        return self._stack(list(self.iter_finish()))


class _Reader:
    def __init__(self, rec, builder):
        self.blocks, self.builder = iter(rec.stream(layout="soa", coalesce=True)), builder
        self.ready, self.done = None, False

    def fill(self, out):
        got = 0
        while got < len(out):
            if self.ready is None or not len(self.ready):
                if self.done:
                    return got
                blk = next(self.blocks, None)
                if blk is None:
                    self.done, self.ready = True, self.builder.finish()
                else:
                    self.ready = self.builder.push(blk)
                continue
            n = min(len(out) - got, len(self.ready))
            out[got:got + n] = self.ready[:n]
            self.ready, got = self.ready[n:], got + n
        return got


@_dataclass
class Dataset:
    name: str
    labels: object
    splits: dict = _field(default_factory=dict)
    geometry: object = None
    num_classes: object = None
    filter: object = None
    open_kwargs: object = None
    remote: object = None

    def pairs(self, split):
        if split not in self.splits:
            raise ValueError(f"{self.name}: split must be one of {sorted(self.splits)}, not {split!r}")
        return list(self.splits[split])


def register(name, *, labels, geometry=None, num_classes=None, filter=None, open_kwargs=None, remote=None, **splits):
    key = str(name).lower()
    _DATASETS[key] = Dataset(key, labels, splits, None if geometry is None else tuple(geometry), num_classes, filter, open_kwargs, remote)
    return _DATASETS[key]


def _replay_cache():
    root = _os.environ.get("EVENT_VISION_SDK_CACHE") or _os.path.join(_os.path.expanduser("~"), ".cache", "event-vision-sdk", "tensors")
    return _os.path.join(_os.path.dirname(root.rstrip("/\\")), "replay")


def replay_path(path):
    path = _os.path.expanduser(_os.fspath(path))
    if path.lower().endswith(".raw"):
        return path
    st = _os.stat(path)
    key = _hashlib.sha256(f"{_os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    out = _os.path.join(_replay_cache(), f"{_os.path.basename(path)}_{key}.raw")
    if not _os.path.exists(out):
        _os.makedirs(_os.path.dirname(out), exist_ok=True)
        tmp = f"{out}.{_os.getpid()}.tmp.raw"
        _n.write(tmp, _n._read(path), format="evt21")
        _os.replace(tmp, out)
    return out
