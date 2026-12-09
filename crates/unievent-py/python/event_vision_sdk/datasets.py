import json as _json
import os as _os
import re as _re
import tarfile as _tarfile
import zipfile as _zipfile
from pathlib import Path as _Path

from ._native import dataset_names as _names
from ._native import fetch_dataset as _fetch
from ._native import fetch_dataset_all as _fetch_all
from ._native import dataset_read_options as _read_options
from .input import _DATASETS
from .input import register

__all__ = ["Detection", "DatasetUnavailable", "NMNIST", "collate", "fetch", "fetch_all", "load", "names", "profile", "profiles", "read_options", "register"]


def names():
    """The dataset names in the registry."""
    return list(_names()) + sorted(k for k, v in _DATASETS.items() if v.splits)


def read_options(dataset):
    geometry, columns, timestamp_unit, stream, convention = _read_options(dataset)
    return {k: v for k, v in (("geometry", geometry), ("columns", columns), ("timestamp_unit", timestamp_unit), ("stream", stream), ("convention", convention)) if v is not None}


def _root(root):
    return _os.fspath(root) if root is not None else _os.path.join(_os.path.expanduser("~"), ".cache", "event-vision-sdk", "datasets")


_ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


def _top(name, dest):
    parts = name.replace("\\", "/").split("/")
    if name.startswith(("/", "\\")) or (len(name) > 1 and name[1] == ":") or ".." in parts:
        raise ValueError(f"archive member {name!r} is unsafe: absolute paths and '..' are refused")
    parts = [part for part in parts if part not in ("", ".")]
    if parts and _os.path.commonpath([dest, _os.path.realpath(_os.path.join(dest, *parts))]) != dest:
        raise ValueError(f"archive member {name!r} would land outside {dest}")
    return parts[0] if parts else None


def _unpack(archive, sha256, dest=None):
    dest = _os.path.realpath(dest or _os.path.dirname(archive))
    _os.makedirs(dest, exist_ok=True)
    marker = _os.path.join(dest, "." + _os.path.basename(archive) + ".unpacked")
    tops = set()
    if _os.path.exists(marker):
        with open(marker, encoding="utf-8") as fh:
            recorded = fh.read().splitlines()
        if recorded[0] == sha256 and all(_os.path.exists(_os.path.join(dest, t)) for t in recorded[1:] if t):
            tops = {t for t in recorded[1:] if t}
    if not tops:
        if archive.lower().endswith(".zip"):
            with _zipfile.ZipFile(archive) as zf:
                infos = zf.infolist()
                for info in infos:
                    _top(info.filename, dest)
                    if (info.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError(f"archive member {info.filename!r} is a link; refused")
                tops = {_top(info.filename, dest) for info in infos} - {None}
                for info in infos:
                    zf.extract(info, dest)
        else:
            with _tarfile.open(archive) as tf:
                members = tf.getmembers()
                for m in members:
                    _top(m.name, dest)
                    if not (m.isreg() or m.isdir()):
                        raise ValueError(f"archive member {m.name!r} is a link or device file; refused")
                tops = {_top(m.name, dest) for m in members} - {None}
                kw = {"filter": "data"} if hasattr(_tarfile, "data_filter") else {}
                for m in members:
                    tf.extract(m, dest, set_attrs=False, **kw)
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write("\n".join([sha256, *sorted(tops)]) + "\n")
    if len(tops) == 1:
        only = _os.path.join(dest, next(iter(tops)))
        if _os.path.isdir(only):
            return only
    return dest


def fetch(dataset, split="test", root=None, *, download=False, unpack=False):
    """Locate one split of a dataset under ``root`` (default ``~/.cache/event-vision-sdk/datasets``) as a dict of ``path``, ``sha256`` and ``downloaded``;
    it downloads only with ``download=True``. With ``unpack=True`` a zip or tar archive is extracted beside itself,
    refusing absolute paths, ``..`` and links, and ``path`` is the extracted folder (the archive's only top folder, else
    its directory) with ``archive`` holding the archive; any other file is returned as it is.
    """
    path, sha256, downloaded = _fetch(dataset, split, _root(root), download=download)
    got = {"path": path, "sha256": sha256, "downloaded": downloaded}
    if unpack and str(path).lower().endswith(_ARCHIVES):
        got["archive"] = path
        got["path"] = _Path(_unpack(_os.fspath(path), sha256))
    return got


def fetch_all(dataset, split="test", root=None, *, download=False, limit=None):
    """Locate every registry file of one split of a dataset (the first ``limit`` with ``limit``), as a list of dicts like ``fetch`` returns."""
    return [{"path": p, "sha256": s, "downloaded": d} for p, s, d in _fetch_all(dataset, split, _root(root), download=download, limit=limit)]


_PROFILES = _os.path.join(_os.path.dirname(__file__), "profiles")


def profiles():
    """The dataset names that have profiles, each with its profile versions."""
    out = {}
    for f in sorted(_os.listdir(_PROFILES)):
        m = _re.fullmatch(r"(.+)\.(v\d+)\.json", f)
        if m:
            out.setdefault(m.group(1), []).append(m.group(2))
    return out


def profile(name, version="v1"):
    """The settings of one dataset profile as a dict."""
    path = _os.path.join(_PROFILES, f"{str(name).strip().lower().replace('_', '-')}.{version}.json")
    if not _os.path.isfile(path):
        raise KeyError(f"no profile {version!r} for {name!r}; available: {profiles()}")
    with open(path, encoding="utf-8") as f:
        return _json.load(f)


def __getattr__(name):
    if name in ("Detection", "NMNIST"):
        from . import _datasets_torch
        return getattr(_datasets_torch, name)
    if name in ("DatasetUnavailable", "collate", "load"):
        from . import _profiles
        return getattr(_profiles, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
