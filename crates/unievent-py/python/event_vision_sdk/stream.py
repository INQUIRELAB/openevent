import asyncio
import atexit
import concurrent.futures
import os
import re
import signal
import sys
import threading
import time
import types
import urllib.parse
import urllib.request
import weakref

import numpy as np

from . import _native

__all__ = ["EventWindow", "EventStreamHandle", "stream", "source_kind"]

EVENT_DTYPE = _native.EVENT_DTYPE
SHM_MAGIC = b"EMHS"
_EVENT_TYPES = ("event_camera_msgs/msg/EventPacket", "dvs_msgs/msg/EventArray", "prophesee_event_msgs/msg/EventArray")
_LIVE = weakref.WeakSet()


class EventWindow:
    __slots__ = ("events", "n_events", "width", "height", "t_start_us", "t_end_us", "window_idx", "close_mono_ns",
                 "handoff_us", "dropped_events", "tiles", "rvt_voxels", "source_kind", "partial")

    def __init__(self, events, width, height, t_start_us, t_end_us, window_idx, close_mono_ns, handoff_us,
                 dropped_events, tiles, rvt_voxels, source_kind, partial=False, n_events=None):
        self.events = events
        self.n_events = int(len(events) if n_events is None else n_events)
        self.width, self.height = int(width), int(height)
        self.t_start_us, self.t_end_us = int(t_start_us), int(t_end_us)
        self.window_idx = int(window_idx)
        self.close_mono_ns = int(close_mono_ns)
        self.handoff_us = float(handoff_us)
        self.dropped_events = int(dropped_events)
        self.tiles = tiles
        self.rvt_voxels = rvt_voxels
        self.source_kind = source_kind
        self.partial = bool(partial)

    def __repr__(self):
        return (f"EventWindow({self.source_kind} #{self.window_idx} [{self.t_start_us}, {self.t_end_us}) us, "
                f"{self.n_events} events, handoff {self.handoff_us:.0f} us, dropped {self.dropped_events})")


def _records(u64):
    return u64.view(EVENT_DTYPE)


def _as_u64(records):
    a = np.ascontiguousarray(records)
    if a.dtype != EVENT_DTYPE:
        a = a.astype(EVENT_DTYPE)
    return a.view(np.uint64)


def _shm_path(spec):
    s = str(spec)
    if s.startswith("shm://"):
        s = s[6:]
        if s.isdigit():
            return f"/dev/shm/event_studio_{s}.shm"
        return s
    if s.startswith(("http://", "https://")):
        u = urllib.parse.urlparse(s)
        port = u.port or 8070
        try:
            import json
            with urllib.request.urlopen(f"http://{u.hostname or '127.0.0.1'}:{port}/api/v1/shm", timeout=2) as r:
                info = json.loads(r.read())
            if info.get("enabled") and info.get("path"):
                return info["path"]
        except OSError:
            pass
        return f"/dev/shm/event_studio_{port}.shm"
    return s


def source_kind(source):
    if isinstance(source, EventStreamHandle):
        return source.source_kind
    s = os.fspath(source) if not isinstance(source, str) else source
    if s.startswith("ros2://"):
        return "ros2_topic"
    if s.startswith(("shm://", "http://", "https://")):
        return "shm"
    low = s.lower()
    if low.endswith(".mcap") and os.path.isfile(s) and _ros2_mcap(s):
        return "ros2_mcap"
    if low.endswith(".db3"):
        return "ros2_db3"
    if os.path.isdir(s) and os.path.exists(os.path.join(s, "metadata.yaml")):
        files = sorted(os.listdir(s))
        if any(f.endswith(".db3") for f in files):
            return "ros2_db3"
        if any(f.endswith(".mcap") for f in files):
            return "ros2_mcap"
    base = os.path.basename(s)
    if s.startswith("/dev/shm/") and base.startswith("event_studio_") and base.endswith(".shm"):
        return "shm"
    if os.path.isfile(s) and not low.endswith((".raw", ".h5", ".hdf5", ".aedat4", ".dat", ".mcap", ".db3")):
        try:
            with open(s, "rb") as f:
                head = f.read(4)
        except OSError:
            head = b""
        if head == SHM_MAGIC:
            return "shm"
    for ext, kind in ((".raw", "raw"), (".h5", "h5"), (".hdf5", "h5"), (".aedat4", "aedat4"), (".dat", "dat")):
        if low.endswith(ext):
            return kind
    return "file"


def _ros2_mcap(path):
    try:
        return any(t in _EVENT_TYPES for _, _, t, _ in _native.mcap_channels(path, 64))
    except (OSError, ValueError):
        return False


_NO_EVENTS = np.zeros(0, np.uint64)


def _tb(time_base):
    if time_base not in ("relative", "absolute"):
        raise ValueError(f"time_base must be 'relative' or 'absolute', not {time_base!r}")
    return time_base


class _Source:
    kind = "file"
    width = height = 0

    def close(self):
        pass

    def drain(self):
        return 0

    def stats(self):
        return {}


class _ShmSource(_Source):
    kind = "shm"

    def __init__(self, spec, window_us, grid, rvt, start_at, timeout_ms, keep):
        self.path = _shm_path(spec)
        self.reader = _native.ShmRingReader(self.path, window_us=window_us, grid=grid, rvt=rvt, start_at=start_at, keep_events=keep)
        self.width, self.height = self.reader.geometry
        self.timeout_ms = timeout_ms
        self.final = None

    def next(self):
        ev, tiles, vox, t0, t1, n, partial, close_ns, handoff, dropped = self.reader.read_window_fused(self.timeout_ms)
        return _records(ev), n, tiles, vox, t0, t1, partial, close_ns, handoff, dropped

    def drain(self):
        return 0 if self.reader.closed else self.reader.drain_to_latest()

    def close(self):
        if not self.reader.closed:
            self.final = self.reader.stats()
            self.reader.close()

    def stats(self):
        return self.final if self.reader.closed and self.final else self.reader.stats()


class _Pacer:
    def __init__(self, pace):
        self.pace = float(pace or 0.0)
        self.anchor = None

    def wait(self, t_end_us):
        now = time.monotonic_ns()
        if self.pace <= 0:
            return now, 0.0
        if self.anchor is None:
            self.anchor = (now, t_end_us)
            return now, 0.0
        target = self.anchor[0] + int((t_end_us - self.anchor[1]) * 1000 / self.pace)
        while True:
            now = time.monotonic_ns()
            d = target - now
            if d <= 0:
                return now, (now - target) / 1000.0
            if d > 400_000:
                time.sleep((d - 300_000) / 1e9)


def _raw_is_evt3(path):
    try:
        with open(path, "rb") as f:
            while True:
                line = f.readline()
                if not line.startswith(b"%"):
                    return False
                low = line.lower().replace(b" ", b"")
                if b"evt3" in low:
                    return True
                if line.startswith(b"% end"):
                    return False
    except OSError:
        return False


class _FileSource(_Source):
    def __init__(self, path, kind, window_us, grid, rvt, pace, loop, keep, time_base):
        from . import open as _open
        self.path, self.kind, self.window_us, self.grid, self.rvt, self.loop = path, kind, window_us, grid, rvt, loop
        self.keep, self.time_base = keep, time_base
        self._open = _open
        rec = _open(path, time_base="first" if time_base == "relative" else "absolute")
        g = rec.geometry or (1280, 720)
        self.width, self.height = int(g[0]), int(g[1])
        self.native = not keep and kind == "raw" and _raw_is_evt3(path)
        self.reader = "native-evt3" if self.native else "sdk"
        self.pacer = _Pacer(pace)
        self.passes = 0
        self.events_total = 0
        self.last_end = None
        self.shift = 0
        self.rebase = False
        self.late = 0
        self._start(rec)

    def _start(self, rec=None):
        if self.native:
            if getattr(self, "win", None) is not None:
                self.late += int(self.win.stats()["late_events"])
            self.win = _native.RawEvt3Windows(self.path, self.width, self.height, window_us=self.window_us, grid=self.grid,
                                              rvt=self.rvt, keep_events=False, time_base=self.time_base)
        else:
            self.rec = rec if rec is not None else self._open(self.path, time_base="first" if self.time_base == "relative" else "absolute")
            self.it = iter(self.rec.stream(delta_t=self.window_us, skip_empty=False))

    def _pull(self):
        if self.native:
            r = self.win.next_window()
            if r is None:
                return None
            ev, tiles, vox, t0, t1, n, partial = r
            return None, n, tiles, vox, t0, t1, partial
        try:
            rec = next(self.it)
        except StopIteration:
            return None
        return np.asarray(rec), None, None, None, *(int(v) for v in self.it.window), False

    def next(self):
        while True:
            r = self._pull()
            if r is not None:
                break
            if not self.loop or self.last_end is None:
                return None
            self.passes += 1
            self._start()
            self.rebase = True
        rec, n, tiles, vox, t0, t1, partial = r
        if self.rebase:
            self.shift = self.last_end - t0
            self.rebase = False
        if self.shift:
            if rec is not None and self.keep:
                rec = rec.copy()
                rec["t"] += self.shift
            t0, t1 = t0 + self.shift, t1 + self.shift
        self.last_end = t1
        if rec is not None:
            u = _as_u64(rec)
            n = len(rec)
            tiles, vox = _native.events_to_tiles_and_rvt(u, self.width, self.height, self.grid, self.rvt)
            ev = u.view(EVENT_DTYPE) if self.keep else _records(_NO_EVENTS)
        else:
            ev = _records(_NO_EVENTS)
        self.events_total += int(n)
        close_ns, lag = self.pacer.wait(t1)
        return ev, n, tiles, vox, t0, t1, partial, close_ns, lag, 0

    def stats(self):
        late = self.late + (int(self.win.stats()["late_events"]) if self.native else 0)
        return {"path": self.path, "events_total": self.events_total, "loops": self.passes, "pace": self.pacer.pace,
                "reader": self.reader, "keep_events": self.keep, "time_base": self.time_base, "late_events": late}


class _BagSource(_Source):
    kind = "ros2_mcap"

    def __init__(self, path, topic, window_us, grid, rvt, pace, encoding, keep, time_base):
        self.files = _bag_files(path, ".mcap")
        self.pacer = _Pacer(pace)
        self.events_total = 0
        self.final = None
        self.win = _native.Ros2BagWindows(self.files, topic=topic, window_us=window_us, grid=grid, rvt=rvt, encoding=encoding,
                                          keep_events=keep, time_base=time_base)
        self.width, self.height = self.win.geometry

    def next(self):
        if self.win is None:
            return None
        r = self.win.next_window()
        if r is None:
            return None
        ev, tiles, vox, t0, t1, n, partial = r
        if not self.width:
            self.width, self.height = self.win.geometry
        self.events_total += n
        close_ns, lag = self.pacer.wait(t1)
        return _records(ev), n, tiles, vox, t0, t1, partial, close_ns, lag, 0

    def close(self):
        win, self.win = self.win, None
        if win is not None:
            self.final = dict(win.stats())
            self.final["files"] = self.files
        del win

    def stats(self):
        if self.win is None:
            return dict(self.final or {"files": self.files})
        s = dict(self.win.stats())
        s["files"] = self.files
        return s


def _natural(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


_YAML_ESC = {"0": "\0", "a": "\a", "b": "\b", "t": "\t", "\t": "\t", "n": "\n", "v": "\v", "f": "\f", "r": "\r", "e": "\x1b",
             " ": " ", '"': '"', "/": "/", "\\": "\\", "N": "\x85", "_": "\xa0", "L": "\u2028", "P": "\u2029"}
_WS = " \t\r\n"


def _yaml_fold(s, i, out):
    while out and out[-1] in " \t":
        out.pop()
    breaks = 0
    while i < len(s) and s[i] in _WS:
        breaks += s[i] == "\n"
        i += 1
    out.append(" " if breaks <= 1 else "\n" * (breaks - 1))
    return i


def _yaml_quoted(s, i):
    q, out = s[i], []
    i += 1
    while i < len(s):
        c = s[i]
        if c == q:
            if q == "'" and s[i + 1:i + 2] == "'":
                out.append("'")
                i += 2
                continue
            return "".join(out), i + 1
        if c == "\n":
            i = _yaml_fold(s, i, out)
        elif q == '"' and c == "\\":
            e = s[i + 1:i + 2]
            n = {"x": 2, "u": 4, "U": 8}.get(e)
            if n:
                out.append(chr(int(s[i + 2:i + 2 + n], 16)))
                i += 2 + n
            elif e == "\n":
                i += 2
                while i < len(s) and s[i] in " \t":
                    i += 1
            elif e in _YAML_ESC:
                out.append(_YAML_ESC[e])
                i += 2
            else:
                raise ValueError(f"unknown escape \\{e} in a double-quoted scalar")
        else:
            out.append(c)
            i += 1
    raise ValueError("unterminated quoted scalar")


def _yaml_skip(s, i, stop_at_newline=False):
    while i < len(s):
        c = s[i]
        if c == "\n" and stop_at_newline:
            return i
        if c in _WS:
            i += 1
        elif c == "#" and (i == 0 or s[i - 1] in _WS):
            j = s.find("\n", i)
            i = len(s) if j < 0 else j
        else:
            return i
    return i


def _yaml_flow_list(s, i):
    out, i, want_item = [], i + 1, True
    while True:
        i = _yaml_skip(s, i)
        if i >= len(s):
            raise ValueError("unterminated flow sequence")
        c = s[i]
        if c == "]":
            return out
        if c == ",":
            if want_item:
                raise ValueError("empty entry in a flow sequence")
            want_item = True
            i += 1
            continue
        if not want_item:
            raise ValueError("missing comma in a flow sequence")
        if c in "'\"":
            v, i = _yaml_quoted(s, i)
        elif c in "[]{}":
            raise ValueError("nested collections are not file names")
        else:
            j = i
            while j < len(s) and s[j] not in ",[]{}" and not (s[j] == "#" and s[j - 1] in _WS):
                j += 1
            v = " ".join(s[i:j].split())
            i = j
        out.append(v)
        want_item = False


def _yaml_file_list(s, i):
    while i < len(s) and s[i] in " \t":
        i += 1
    if s.startswith("[", i):
        return _yaml_flow_list(s, i)
    j = _yaml_skip(s, i, stop_at_newline=True)
    if j < len(s) and s[j] != "\n":
        e = s.find("\n", j)
        v = s[j:len(s) if e < 0 else e].split(" #", 1)[0].strip()
        if v in ("~", "null", "Null", "NULL"):
            return []
        raise ValueError(f"relative_file_paths is {v!r}, not a list")
    out, pos = [], j
    while pos < len(s):
        start = pos + 1
        end = s.find("\n", start)
        end = len(s) if end < 0 else end
        line = s[start:end]
        body = line.lstrip(" \t")
        if not body.strip() or body.startswith("#"):
            pos = end
            continue
        if not (body == "-" or body.startswith(("- ", "-\t"))):
            break
        k = _yaml_skip(s, start + len(line) - len(body) + 1, stop_at_newline=True)
        if k < len(s) and s[k] in "'\"":
            v, k = _yaml_quoted(s, k)
            k = _yaml_skip(s, k, stop_at_newline=True)
            if k < len(s) and s[k] != "\n":
                raise ValueError("text after a quoted file name")
            pos = k
        else:
            e = k
            while e < end and not (s[e] == "#" and s[e - 1] in _WS):
                e += 1
            v = s[k:e].strip()
            pos = end
        out.append(v)
    return out


def _metadata_order(path):
    meta = os.path.join(path, "metadata.yaml")
    try:
        with open(meta, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return []
    m = re.search(r"^[ \t]*relative_file_paths[ \t]*:", text, re.M)
    if m is None:
        return []
    try:
        names = _yaml_file_list(text, m.end())
    except (ValueError, IndexError) as e:
        raise ValueError(f"{meta}: cannot read relative_file_paths ({e})") from None
    return [os.path.basename(v) for v in names if v]


def _bag_files(path, ext):
    if os.path.isdir(path):
        names = [f for f in os.listdir(path) if f.endswith(ext)]
        if not names:
            raise ValueError(f"{path}: no {ext} file in the bag folder")
        listed = [f for f in dict.fromkeys(_metadata_order(path)) if f in names]
        rest = sorted((f for f in names if f not in listed), key=_natural)
        return [os.path.join(path, f) for f in listed + rest]
    return [path]


class _Db3Source(_Source):
    kind = "ros2_db3"

    def __init__(self, path, topic, window_us, grid, rvt, pace, encoding, keep, time_base):
        import sqlite3
        self.files = _bag_files(path, ".db3")
        self.pacer = _Pacer(pace)
        self.dec = None
        self.con = None
        self.cur = None
        self.args = (topic, window_us, grid, rvt, encoding, keep, time_base)
        self.events_total = 0
        self.msg_type = None
        self._sqlite = sqlite3
        self.i = -1
        self._next_file()
        self.width = self.height = 0

    def _next_file(self):
        self.i += 1
        if self.i >= len(self.files):
            return False
        topic, window_us, grid, rvt, encoding, keep, time_base = self.args
        con = self._sqlite.connect(f"file:{self.files[self.i]}?mode=ro", uri=True, check_same_thread=False)
        self.con = con
        rows = con.execute("SELECT id, name, type FROM topics").fetchall()
        pick = [r for r in rows if (topic is None or r[1] == topic) and r[2] in _EVENT_TYPES]
        if not pick:
            self._close_db()
            raise ValueError(f"{self.files[self.i]}: no event topic{' named ' + topic if topic else ''} among {[(r[1], r[2]) for r in rows]}")
        tid, self.topic, self.msg_type = pick[0]
        if self.dec is None:
            self.dec = _native.Ros2EventDecoder(self.msg_type, window_us=window_us, grid=grid, rvt=rvt, encoding=encoding,
                                                keep_events=keep, time_base=time_base)
        self.cur = con.execute("SELECT data FROM messages WHERE topic_id = ? ORDER BY timestamp, id", (tid,))
        return True

    def next(self):
        while True:
            r = self.dec.pop_window()
            if r is not None:
                break
            if self.con is None:
                return None
            row = self.cur.fetchone() if self.cur is not None else None
            if row is None:
                self._close_db()
                if not self._next_file():
                    self.cur = None
                    self.dec.finish()
                    r = self.dec.pop_window()
                    if r is None:
                        return None
                    break
                continue
            self.dec.push(bytes(row[0]))
        ev, tiles, vox, t0, t1, n, partial = r
        self.width, self.height = self.dec.geometry
        self.events_total += n
        close_ns, lag = self.pacer.wait(t1)
        return _records(ev), n, tiles, vox, t0, t1, partial, close_ns, lag, 0

    def _close_db(self):
        cur, con, self.cur, self.con = self.cur, self.con, None, None
        if cur is not None:
            cur.close()
        if con is not None:
            con.close()

    def close(self):
        self.i = len(self.files)
        self._close_db()

    def stats(self):
        s = dict(self.dec.stats()) if self.dec else {}
        s.update(files=self.files, msg_type=self.msg_type, open=self.con is not None)
        return s


class _TopicSource(_Source):
    kind = "ros2_topic"

    def __init__(self, url, window_us, grid, rvt, timeout_ms, encoding, keep, time_base, msg_type=None):
        u = urllib.parse.urlparse(url)
        q = urllib.parse.parse_qs(u.query)
        topic = (u.netloc + u.path) if u.netloc else u.path
        self.topic = "/" + topic.lstrip("/")
        want = (q.get("type") or [msg_type or "event_camera_msgs/msg/EventPacket"])[0]
        transport = (q.get("transport") or ["auto"])[0]
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        cls, wire = None, want
        if transport in ("auto", "native"):
            pkg, _, name = want.split("/")
            try:
                cls = getattr(__import__(pkg + ".msg", fromlist=[name]), name)
            except (ImportError, AttributeError):
                if transport == "native":
                    raise
        if cls is None:
            from std_msgs.msg import UInt8MultiArray as cls
            wire = "std_msgs/msg/UInt8MultiArray"
        self.msg_type, self.wire = want, wire
        self.dec = _native.Ros2EventDecoder(wire if wire != want else want, window_us=window_us, grid=grid, rvt=rvt, encoding=encoding,
                                            keep_events=keep, time_base=time_base)
        self.lock = threading.Lock()
        self.ready = threading.Condition(self.lock)
        self.timeout_ms = timeout_ms
        self.received = 0
        self.bytes = 0
        self.last_rx_ns = 0
        self.errors = 0
        self.ctx = rclpy.Context()
        rclpy.init(context=self.ctx)
        self.node = rclpy.create_node(f"openevent_stream_{os.getpid()}_{id(self) & 0xFFFF:x}", context=self.ctx)
        qos = QoSProfile(depth=int((q.get("depth") or ["1000"])[0]), reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.sub = self.node.create_subscription(cls, self.topic, self._cb, qos, raw=True)
        self.ex = SingleThreadedExecutor(context=self.ctx)
        self.ex.add_node(self.node)
        self.stop = threading.Event()
        self.closed = False
        self.thread = threading.Thread(target=self._spin, name="openevent-ros2", daemon=True)
        self.thread.start()
        self.width = self.height = 0

    def _spin(self):
        while not self.stop.is_set():
            try:
                self.ex.spin_once(timeout_sec=0.02)
            except Exception:
                if self.stop.is_set():
                    break
                raise

    def _cb(self, data):
        with self.lock:
            try:
                self.dec.push(data)
            except ValueError:
                self.errors += 1
                return
            self.received += 1
            self.bytes += len(data)
            self.last_rx_ns = time.monotonic_ns()
            self.ready.notify_all()

    def next(self):
        deadline = time.monotonic() + self.timeout_ms / 1000.0
        with self.lock:
            while True:
                r = self.dec.pop_window()
                if r is not None:
                    break
                rem = deadline - time.monotonic()
                if rem <= 0 or self.stop.is_set():
                    r = self.dec.flush_timeout()
                    break
                self.ready.wait(rem)
            rx = self.last_rx_ns
            self.width, self.height = self.dec.geometry
        ev, tiles, vox, t0, t1, n, partial = r
        now = time.monotonic_ns()
        return _records(ev), n, tiles, vox, t0, t1, partial, now, (now - rx) / 1000.0 if rx else 0.0, 0

    def wake(self):
        self.stop.set()
        with self.lock:
            self.ready.notify_all()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.wake()
        self.thread.join(timeout=5.0)
        import rclpy
        try:
            self.ex.remove_node(self.node)
            self.node.destroy_subscription(self.sub)
            self.node.destroy_node()
            self.ex.shutdown(timeout_sec=1.0)
        finally:
            if self.ctx.ok():
                rclpy.shutdown(context=self.ctx)

    def stats(self):
        with self.lock:
            s = dict(self.dec.stats())
        s.update(topic=self.topic, msg_type=self.msg_type, wire_type=self.wire, messages=self.received, bytes=self.bytes, decode_errors=self.errors,
                 closed=self.closed, spin_alive=self.thread.is_alive())
        return s


class EventStreamHandle:
    def __init__(self, src, *, window_us, max_windows=None, duration_s=None):
        self._src = src
        self.source_kind = src.kind
        self.window_us = int(window_us)
        self.max_windows = max_windows
        self.duration_s = duration_s
        self._idx = 0
        self._t0 = None
        self._closed = False
        self._lock = threading.Lock()
        self._pool = None
        self._dropped = 0
        self._events = 0
        self._partial = 0
        self._drained = 0
        self.keep_events = True
        self.time_base = "relative"
        _LIVE.add(self)

    @property
    def width(self):
        return self._src.width

    @property
    def height(self):
        return self._src.height

    @property
    def closed(self):
        return self._closed

    def _next(self):
        with self._lock:
            if self._closed:
                self._src.close()
                return None
            if self.max_windows is not None and self._idx >= self.max_windows:
                return None
            if self.duration_s is not None and self._t0 is not None and time.monotonic() - self._t0 >= self.duration_s:
                return None
            r = self._src.next()
            if r is None:
                return None
            ev, n, tiles, vox, t0, t1, partial, close_ns, handoff, dropped = r
            if self._t0 is None:
                self._t0 = time.monotonic()
            w = EventWindow(ev, self._src.width, self._src.height, t0, t1, self._idx, close_ns, handoff, dropped,
                            tiles, vox, self.source_kind, partial, n)
            self._idx += 1
            self._dropped += dropped
            self._events += w.n_events
            self._partial += int(partial)
            return w

    def __iter__(self):
        return self

    def __next__(self):
        w = self._next()
        if w is None:
            self.close()
            raise StopIteration
        return w

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._pool is None:
            self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="openevent-stream")
        w = await asyncio.get_running_loop().run_in_executor(self._pool, self._next)
        if w is None:
            self.close()
            raise StopAsyncIteration
        return w

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.close()
        return False

    def drain_to_latest(self):
        with self._lock:
            n = self._src.drain()
            self._drained += n
            return n

    def close(self):
        if self._closed:
            return
        self._closed = True
        if isinstance(self._src, _TopicSource):
            self._src.wake()
        with self._lock:
            self._src.close()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
        _LIVE.discard(self)

    def _abort(self):
        if self._closed:
            return
        self._closed = True
        if isinstance(self._src, _TopicSource):
            self._src.wake()
        if self._lock.acquire(blocking=False):
            try:
                self._src.close()
            finally:
                self._lock.release()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
        _LIVE.discard(self)

    def stats(self):
        s = {"source_kind": self.source_kind, "windows": self._idx, "events_total": self._events,
             "dropped_events": self._dropped, "partial_windows": self._partial, "closed": self._closed,
             "width": self.width, "height": self.height, "window_us": self.window_us, "keep_events": self.keep_events,
             "time_base": self.time_base, "drained_events": self._drained}
        src = self._src.stats()
        s["source"] = src
        if "dropped_events" in src:
            s["dropped_events"] = int(src["dropped_events"])
        return s

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _close_all():
    for h in list(_LIVE):
        try:
            h.close()
        except Exception:
            pass


atexit.register(_close_all)


def _abort_all():
    try:
        _native.shm_release_all()
    except Exception:
        pass
    for h in list(_LIVE):
        try:
            h._abort()
        except Exception:
            pass
_SIG_DONE = []


def _guard_signals():
    if _SIG_DONE or threading.current_thread() is not threading.main_thread():
        return
    _SIG_DONE.append(True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is None or signal.getsignal(sig) is not signal.SIG_DFL:
            continue

        def handler(signum, frame, _sig=sig):
            _abort_all()
            signal.signal(_sig, signal.SIG_DFL)
            os.kill(os.getpid(), _sig)

        signal.signal(sig, handler)
    prev = signal.getsignal(signal.SIGINT)
    if prev is signal.default_int_handler:

        def on_int(signum, frame):
            _abort_all()
            prev(signum, frame)

        signal.signal(signal.SIGINT, on_int)


def stream(source, *, window_ms=50.0, pace=None, grid=8, rvt_voxels=False, max_windows=None, duration_s=None,
           timeout_ms=200.0, topic=None, encoding=None, start_at="latest", loop=False, time_base="relative", keep_events=True):
    if isinstance(source, EventStreamHandle):
        return source
    time_base = _tb(time_base)
    keep = bool(keep_events)
    window_us = int(round(float(window_ms) * 1000))
    if window_us <= 0:
        raise ValueError("window_ms must be positive")
    src = source if isinstance(source, str) else os.fspath(source)
    kind = source_kind(src)
    if kind == "shm":
        if not sys.platform.startswith("linux"):
            raise OSError("the live event ring is a Linux shared-memory file")
        _guard_signals()
        s = _ShmSource(src, window_us, grid, rvt_voxels, start_at, timeout_ms, keep)
    elif kind == "ros2_topic":
        _guard_signals()
        s = _TopicSource(src, window_us, grid, rvt_voxels, timeout_ms, encoding, keep, time_base)
    elif kind == "ros2_mcap":
        s = _BagSource(src, topic, window_us, grid, rvt_voxels, pace, encoding, keep, time_base)
    elif kind == "ros2_db3":
        s = _Db3Source(src, topic, window_us, grid, rvt_voxels, pace, encoding, keep, time_base)
    else:
        s = _FileSource(src, kind, window_us, grid, rvt_voxels, pace, loop, keep, time_base)
    h = EventStreamHandle(s, window_us=window_us, max_windows=max_windows, duration_s=duration_s)
    h.keep_events, h.time_base = keep, time_base
    return h


def write_ros2_db3(path, topic, msg_type, messages):
    import sqlite3
    if os.path.exists(path):
        raise FileExistsError(path)
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE schema(schema_version INTEGER PRIMARY KEY,ros_distro TEXT NOT NULL);"
        "INSERT INTO schema VALUES (3, 'humble');"
        "CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT NOT NULL,type TEXT NOT NULL,serialization_format TEXT NOT NULL,offered_qos_profiles TEXT NOT NULL);"
        "CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER NOT NULL,timestamp INTEGER NOT NULL, data BLOB NOT NULL);"
        "CREATE INDEX timestamp_idx ON messages (timestamp ASC);")
    con.execute("INSERT INTO topics VALUES (1, ?, ?, 'cdr', '')", (topic, msg_type))
    con.executemany("INSERT INTO messages(topic_id, timestamp, data) VALUES (1, ?, ?)", ((int(t), sqlite3.Binary(d)) for t, d in messages))
    con.commit()
    con.close()


def write_ros2_mcap(path, topic, msg_type, messages, compression="zstd"):
    return _native.mcap_write_ros2(os.fspath(path), topic, msg_type, [(int(t), bytes(d)) for t, d in messages], compression=compression)


def evt3_packets(raw_path, packet_bytes=65536, max_bytes=None, width=None, height=None, stamp_ns=0, period_ns=1_000_000):
    from . import open as _open
    rec = _open(raw_path)
    g = rec.geometry or (1280, 720)
    w, h = width or g[0], height or g[1]
    with open(raw_path, "rb") as f:
        pos = 0
        while True:
            line = f.readline()
            if not line.startswith(b"%"):
                break
            pos = f.tell()
            if line.startswith(b"% end"):
                break
        f.seek(pos)
        seq, sent = 0, 0
        step = max(2, packet_bytes & ~1)
        while max_bytes is None or sent < max_bytes:
            n = step if max_bytes is None else min(step, max_bytes - sent)
            b = f.read(n & ~1)
            if not b:
                return
            yield stamp_ns + seq * period_ns, _native.encode_event_packet_cdr(b, "evt3", int(w), int(h), seq, 0, stamp_ns + seq * period_ns)
            seq += 1
            sent += len(b)


class _StreamModule(types.ModuleType):
    def __call__(self, source, **kwargs):
        return stream(source, **kwargs)


sys.modules[__name__].__class__ = _StreamModule
