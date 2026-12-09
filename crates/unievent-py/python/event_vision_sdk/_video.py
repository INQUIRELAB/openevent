import atexit
import itertools
import os
import shutil
import tempfile

from . import _native as _n

_scratch = []
_count = itertools.count()


def _dir():
    if not _scratch:
        d = tempfile.mkdtemp(prefix="event-vision-sdk-video-")
        atexit.register(shutil.rmtree, d, True)
        _scratch.append(d)
    return _scratch[0]


def _params(params):
    out = []
    for k, v in params.items():
        if isinstance(v, bool):
            v = int(v)
        out.append(f"{k}={v}")
    return ",".join(out)


def simulate(source, out, *, credits=1024, **params):
    """Simulate events from a video or a directory of frames into a RAW file ``out`` and return the capture report;
    raises :class:`ReadError` unless the capture is clean.
    """
    if not str(source).startswith("video:"):
        source = "video:" + os.fspath(source)
    report = _n._simulate(str(source), os.fspath(out), _params(params) or None, credits)
    if not report["clean"]:
        raise _n.ReadError(f"the simulated capture is not clean: {report}")
    return report


def open(source, **params):
    out = os.path.join(_dir(), f"sim-{os.getpid()}-{next(_count)}.raw")
    simulate(source, out, **params)
    return _n.open(out)
