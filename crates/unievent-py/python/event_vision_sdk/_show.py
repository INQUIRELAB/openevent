import os
import sys
import tempfile
import time

import numpy as np

from . import _native as _n

_CHUNK = 1 << 18
WINDOW_US = 33_000
_WIN = "event_vision_sdk"


def _columns(ev):
    a = np.asarray(ev)
    if a.dtype.names is None:
        raise TypeError("expected events with x, y, p and t fields")
    x = np.ascontiguousarray(a["x"], dtype=np.uint16)
    y = np.ascontiguousarray(a["y"], dtype=np.uint16)
    p = np.ascontiguousarray(a["p"] != 0, dtype=np.uint8)
    t = np.ascontiguousarray(a["t"], dtype=np.int64)
    return x, y, p, t


def _chunks(x):
    if isinstance(x, (str, os.PathLike)):
        from . import open as _open
        x = _open(os.fspath(x))
    if isinstance(x, (_n.Events, np.ndarray)):
        a = np.asarray(x)
        for i in range(0, len(a), _CHUNK):
            yield a[i:i + _CHUNK]
        return
    stream = getattr(x, "stream", None)
    if stream is None:
        yield from x
        return
    if getattr(x, "is_live", False):
        yield from stream(delta_t=10_000)
    else:
        yield from stream(n_events=_CHUNK)


def _source(x):
    if isinstance(x, (str, os.PathLike)):
        from . import open as _open
        return _open(os.fspath(x))
    return x


def _scale(src, ev):
    unit = getattr(ev, "time_unit", None) or getattr(src, "time_unit", None)
    return 1000 if unit == "ns" else 1


def _painter(geometry, fps, window, polarity_colors, theme, polarity, afterglow, scale=1):
    if not fps > 0:
        raise ValueError("fps must be positive")
    period = int(1_000_000 // fps) * scale
    window = (int(window) if window is not None else WINDOW_US) * scale
    kw = {}
    if polarity_colors is not None:
        on, off = polarity_colors
        kw = {"on": on, "off": off}
    return _n._Painter(tuple(geometry), window, period, afterglow=afterglow, theme=theme, polarity=polarity, **kw)


def frames(x, *, fps=30, window=None, polarity_colors=None, theme="okabe", polarity="both", afterglow=True, max_frames=None, geometry=None):
    src = _source(x)
    painter = None
    left = sys.maxsize if max_frames is None else int(max_frames)
    for ev in _chunks(src):
        if painter is None:
            g = geometry or getattr(src, "geometry", None) or getattr(ev, "geometry", None)
            if g is None:
                raise ValueError("this input declares no sensor size; pass geometry=(width, height)")
            painter = _painter(g, fps, window, polarity_colors, theme, polarity, afterglow, _scale(src, ev))
        cols = _columns(ev)
        while left > 0:
            used, times, block = painter.feed(*cols)
            left -= len(times)
            for t, f in zip(times, block):
                yield t, f
            if used == len(cols[0]):
                break
            cols = tuple(c[used:] for c in cols)
        if left <= 0:
            return
    if painter is not None and left > 0:
        last = painter.finish()
        if last is not None:
            yield last[0], last[1][0]


def to_frames(x, *, fps=30, window=None, polarity_colors=None, theme="okabe", polarity="both", afterglow=True, max_frames=None, geometry=None, times=False):
    """The frames :func:`show` draws, as an ``(n, 320, 320, 3)`` uint8 array; ``times=True`` also returns each frame's time."""
    got = list(frames(x, fps=fps, window=window, polarity_colors=polarity_colors, theme=theme, polarity=polarity, afterglow=afterglow, max_frames=max_frames, geometry=geometry))
    out = np.stack([f for _, f in got]) if got else np.zeros((0, 320, 320, 3), np.uint8)
    if times:
        return out, np.array([t for t, _ in got], dtype=np.int64)
    return out


def png(frame):
    return _n._png(np.ascontiguousarray(frame, dtype=np.uint8))


def _in_notebook():
    ip = sys.modules.get("IPython")
    if ip is None:
        return False
    shell = getattr(ip, "get_ipython", lambda: None)()
    return shell is not None and shell.__class__.__name__ in ("ZMQInteractiveShell", "Shell", "GoogleShell")


def _terminal(frame, cols=80, out=None):
    out = out or sys.stdout
    h, w, _ = frame.shape
    step = max(1, -(-w // cols))
    small = frame[::step, ::step]
    if small.shape[0] % 2:
        small = small[:-1]
    lines = []
    for r in range(0, small.shape[0], 2):
        top, bot = small[r], small[r + 1]
        lines.append("".join(f"\x1b[38;2;{a[0]};{a[1]};{a[2]}m\x1b[48;2;{b[0]};{b[1]};{b[2]}m▀" for a, b in zip(top, bot)) + "\x1b[0m")
    out.write("\x1b[H" + "\n".join(lines) + "\n")
    out.flush()


def _window_unavailable():
    try:
        import cv2
    except ImportError:
        return "opencv-python is not installed"
    info = getattr(cv2, "getBuildInformation", lambda: "")()
    gui = [line.split(":", 1)[1].strip() for line in info.splitlines() if line.strip().startswith("GUI:")]
    if gui and gui[0].upper() == "NONE":
        return "the installed OpenCV is a headless build without window support"
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return "no display is available (DISPLAY and WAYLAND_DISPLAY are not set)"
    try:
        cv2.namedWindow(_WIN)
    except Exception as e:
        return f"OpenCV could not open a window: {e}"
    return None


def _png_dir(out_dir, exist_ok):
    if out_dir is None:
        return tempfile.mkdtemp(prefix="event-vision-sdk-show-")
    d = os.fspath(out_dir)
    os.makedirs(d, exist_ok=True)
    if not exist_ok and os.listdir(d):
        raise FileExistsError(f"event_vision_sdk.show: {d} is not empty; pass exist_ok=True to add frames to it (existing files are never replaced)")
    return d


def show(x, *, window=None, fps=30, polarity_colors=None, theme="okabe", polarity="both", afterglow=True, max_frames=None, geometry=None, backend="auto", out_dir=None, exist_ok=False, scale=2):
    """Render events, a file or an opened source as Studio's polarity picture in a window, notebook, terminal or numbered PNG files (``backend``)."""
    if backend not in ("auto", "notebook", "opencv", "terminal", "png"):
        raise ValueError(f"backend must be auto, notebook, opencv, terminal or png, not {backend!r}")
    why = None
    if backend == "auto":
        if _in_notebook():
            backend = "notebook"
        else:
            why = _window_unavailable()
            backend = "png" if why else "opencv"
    elif backend == "opencv":
        why = _window_unavailable()
        if why:
            raise RuntimeError(f"event_vision_sdk.show: no window can be opened: {why}")
    d = _png_dir(out_dir, exist_ok) if backend == "png" else None
    gen = frames(x, fps=fps, window=window, polarity_colors=polarity_colors, theme=theme, polarity=polarity, afterglow=afterglow, max_frames=max_frames, geometry=geometry)
    if backend == "notebook":
        return _show_notebook(gen, fps, scale)
    if backend == "opencv":
        import cv2
        n = 0
        for _, f in gen:
            big = np.repeat(np.repeat(f, scale, 0), scale, 1)
            cv2.imshow(_WIN, big[:, :, ::-1])
            n += 1
            if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF in (27, ord("q")):
                break
        cv2.destroyWindow(_WIN)
        return n
    if backend == "terminal":
        n = 0
        for _, f in gen:
            _terminal(f)
            n += 1
        return n
    n = 0
    for _, f in gen:
        with open(os.path.join(d, f"frame_{n:06d}.png"), "xb") as fh:
            fh.write(png(f))
        n += 1
    lead = f"no window was opened because {why}; " if why else ""
    print(f"event_vision_sdk.show: {lead}{n} frames written to {d}", file=sys.stderr)
    return d


def _pace(due):
    wait = due - time.monotonic()
    if wait > 0:
        time.sleep(wait)


def _show_notebook(gen, fps, scale):
    from IPython.display import Image, display
    try:
        import ipywidgets as widgets
    except ImportError:
        widgets = None
    view = None
    n = 0
    due = time.monotonic()
    for _, f in gen:
        data = png(np.repeat(np.repeat(f, scale, 0), scale, 1))
        if view is None and widgets is not None:
            view = widgets.Image(value=data, format="png")
            display(view)
        elif view is None:
            view = display(Image(data=data), display_id=True)
        elif widgets is not None:
            view.value = data
        else:
            view.update(Image(data=data))
        n += 1
        due += 1.0 / fps
        _pace(due)
    return n
