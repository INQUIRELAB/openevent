import builtins as _builtins
import json as _json
import os as _os

from . import _native as _n

_ACCEPTED = ("exact", "kept")


def seal(path, window_us=50000, out=None):
    """Seal ``path`` and return the seal file's path: ``path + ".ueseal"`` beside the source, or ``out`` when given (for a read-only folder)."""
    path = _os.fspath(path)
    text = _n._seal(path, window_us)
    out = path + ".ueseal" if out is None else _os.fspath(out)
    tmp = f"{out}.{_os.getpid()}.tmp"
    try:
        with _builtins.open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        _os.replace(tmp, out)
    except OSError as e:
        raise OSError(e.errno, f"{e.strerror}: cannot write the seal to {out}; pass out=<path> to seal() to write it elsewhere", out) from e
    return out


class Certificate:
    def __init__(self, data):
        self.mode = data["mode"]
        self.window_us = data["window_us"]
        self.t0 = data["t0"]
        self.file_identical = data["file_identical"]
        self.state = data["state"]
        self.time_base = data["time_base"]
        self.metadata_changed = data["metadata_changed"]
        self.verdicts = data["verdicts"]

    def kept(self):
        return [v for v in self.verdicts if v["verdict"] in _ACCEPTED]

    def verdict_at(self, t_us):
        for v in self.verdicts:
            if v["start_us"] <= t_us < v["end_us"]:
                return v["verdict"]
        return "unsealed" if self.mode == "seal" else "unknown"

    def __len__(self):
        return len(self.verdicts)

    def __iter__(self):
        return iter(self.verdicts)

    def __getitem__(self, i):
        return self.verdicts[i]

    def __repr__(self):
        counts = {}
        for v in self.verdicts:
            counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
        return f"Certificate(mode={self.mode!r}, window_us={self.window_us}, time_base={self.time_base!r}, {counts})"


def certify(path, seal=None, window_us=None, time_base="first"):
    path = _os.fspath(path)
    if seal is None:
        text = None
    elif isinstance(seal, dict):
        text = _json.dumps(seal)
    else:
        with _builtins.open(_os.fspath(seal), encoding="utf-8") as fh:
            text = fh.read()
    return Certificate(_json.loads(_n._certify(path, text, window_us, time_base)))
