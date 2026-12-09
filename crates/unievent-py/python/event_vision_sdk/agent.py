import functools
import hashlib
import inspect as _inspect
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

import event_vision_sdk as _ue

SCHEMA = "event_vision_sdk.receipt"
VERSION = 2
SOURCES = ("header", "caller", "inferred", "default")
STATES = ("clean", "clean_except_declared", "unproven", "lossy", "none")
ERROR_TYPES = ("not_found", "unknown_format", "ambiguous", "damaged", "bad_argument", "unsupported", "unavailable",
               "missing_dependency", "unrepresentable", "loss_refused", "write_failed", "internal")
TOOLS = ("inspect", "open_plan", "read", "convert", "represent", "capture", "replay", "diagnose", "ledger", "compare")
DELIVERING = ("inspect", "read", "convert", "represent", "compare", "capture", "replay")
REQUESTED_CAUSES = ("OutsideTimeWindow", "IntentionalFilter", "DroppedColumn")
STATUSES = ("ok", "partial", "error")
CONSUMERS = ("numpy", "arrow", "torch", "events")
from ._native import _representation_kinds

KINDS = _representation_kinds()
SENSOR_KEYS = ("sensor_name", "sensor", "camera", "plugin_name", "generation")
RAW_FORMATS = ("EVT2", "EVT21", "EVT3")
RAW_WRITERS = ("evt2", "evt21", "evt3")
CHUNK = 1 << 20
WHOLE_READ_BYTES = 2 << 30
TRIAL_EVENTS = 100_000
OPEN_PLAN_HINT = "\nfor a receipt with candidates: ue.agent.open_plan(path)"
MAX_WINDOWS = 64
SENSOR_GEOMETRIES = ((128, 128), (240, 180), (304, 240), (346, 260), (640, 480), (1280, 720))
GEOMETRY_KEYS = ("geometry", "width", "height", "sizex", "sizey", "sensor_width", "sensor_height", "resolution")
SELF_DESCRIBING = ("AEDAT4", "HDF5", "MCAP", "NPZ")
PACKED = np.dtype([("t", "<i8"), ("x", "<u2"), ("y", "<u2"), ("p", "u1")])

CAUSE_TEXT = {
    "Unknown": "the file's end cannot prove the recording was complete",
    "TruncatedStream": "bytes at the end that never complete an event word",
    "CorruptPacket": "a packet or chunk that failed to read, decompress or verify",
    "BeforeTimeBase": "event words before the first time reference",
    "ReservedWord": "words of a reserved type, a sign of misaligned data",
    "OutOfGeometry": "pixels outside the sensor geometry",
    "InvalidVectorBase": "EVT 3.0 vectors with no valid base",
    "UnsupportedEventClass": "events of a class this reader does not deliver",
    "SensorTimeHole": "sensor time skipped with no receiver witness",
    "SequenceGap": "frames missing from the receiver sequence numbers",
    "FrameGap": "frames missing from the driver timestamps",
    "QueueOverflow": "a full queue between capture and decode",
    "ReceiverDiscard": "data the receiver dropped",
    "CoverageGap": "a span the capture did not cover",
    "DeclaredStartupGap": "the unproven start of a live capture",
    "TimestampRegression": "timestamps that step backwards",
    "DroppedColumn": "a column dropped on request",
    "InvalidLength": "a record with an invalid length",
    "OutsideTimeWindow": "events outside the requested time window",
    "IntentionalFilter": "events removed by a filter on request",
}
RECOVERY = {
    "TruncatedStream": "decoded every complete word and counted the trailing bytes",
    "CorruptPacket": "skipped the bad packet, decoded the rest and counted the loss as an interval",
    "Unknown": "delivered every event the reader decoded; the file cannot prove its own end",
    "BeforeTimeBase": "dropped the words with no time reference and counted them",
    "OutOfGeometry": "dropped the out-of-geometry pixels and counted them",
    "TimestampRegression": "kept the events in file order and counted the backward steps",
}
DECLARATION_TEXT = {
    "raw_eof": "a RAW file's physical end does not prove the acquisition ended",
    "startup_boundary": "a live source's unproven first boundary",
    "stopping_bytes": "stopping-tail bytes proven empty",
    "dropped_column": "a column dropped on request, zero events",
}
TASKS = (
    ("diagnose", ("wrong", "damag", "corrupt", "broken", "repair")),
    ("voxel_model", ("voxel", "depth", "flow", "reconstruct", "e2vid", "disparity", "stereo")),
    ("time_surface", ("time surface", "time-surface", "timesurface", "corner", "hats", "tracking")),
    ("classify", ("classif", "recogni", "label", "snn", "spiking", "train")),
    ("table", ("arrow", "table", "dataframe", "pandas", "polars", "duckdb", "sql", "parquet")),
    ("denoise", ("denois", "noise", "hot pixel", "filter")),
    ("stream", ("real-time", "realtime", "real time", "stream", "live", "latency", "online")),
    ("visualize", ("show", "visual", "preview", "render", "look at", "plot")),
    ("convert", ("convert", "export", "save as", "transcode")),
)


def omissions(section):
    out = []
    for r in section["records"]:
        amounts = {"events": r["events"]["lo"], "bytes": r["bytes"], "packets": r["packets"], "frames": r["frames"]}
        if not any(amounts.values()):
            continue
        requested = r["declared"] or r["cause"] in REQUESTED_CAUSES
        what = ", ".join(f"{_plain(v)} {k}" for k, v in amounts.items() if v)
        out.append({"stage": r["stage"], "cause": r["cause"], "events": r["events"], "bytes": r["bytes"], "packets": r["packets"],
                    "frames": r["frames"], "windows": None, "requested": requested,
                    "why": f"{what} not delivered: " + ("a boundary the source declares or the caller asked for" if requested else CAUSE_TEXT.get(r["cause"], r["cause"]))})
    return out


def _omission(stage, cause, requested, why, windows=None):
    return {"stage": stage, "cause": cause, "events": _interval(0, None), "bytes": 0, "packets": 0, "frames": 0, "windows": windows,
            "requested": requested, "why": why}


class AgentError(Exception):
    """A failed tool call: ``type`` (one of ``ERROR_TYPES``), ``message``, ``hint`` and ``next``."""
    def __init__(self, type, message, hint=None, next=None):
        super().__init__(message)
        self.type, self.message, self.hint, self.next = type, message, hint, next


class Result:
    """What a tool returns: ``value`` (``None`` on error) and ``receipt``."""
    __slots__ = ("value", "receipt")

    def __init__(self, value, receipt):
        self.value, self.receipt = value, receipt

    @property
    def ok(self):
        """True when the receipt's status is ok."""
        return self.receipt["ok"]

    @property
    def explain(self):
        """The receipt's one-sentence explanation."""
        return self.receipt["explain"]

    def __repr__(self):
        return f"Result(tool={self.receipt['tool']!r}, ok={self.ok}, explain={self.explain!r})"


def _cause_text(r):
    if r["cause"] == "Unknown" and r["stage"] != "Io":
        return f"the {r['stage'].lower()} stage cannot prove it saw every event"
    if (r["stage"], r["cause"]) == ("Io", "TruncatedStream") and r["first_offset"] is not None:
        return f"the read stopped at damaged bytes at offset {r['first_offset']:,}; {r['bytes']:,} bytes after it were not decoded"
    return CAUSE_TEXT.get(r["cause"], r["cause"])


def _interval(lo, hi):
    return {"lo": int(lo), "hi": None if hi is None else int(hi),
            "certainty": "exact" if hi == lo else "unknown" if hi is None else "between"}


def _plain(n):
    return f"{n:,}"


def _why(state, lost, declarations, damage, records):
    if state == "none":
        return "This tool reads no events, so it carries no ledger."
    if state == "clean":
        return "Clean: the reader accounts for every event; nothing was lost."
    if state == "clean_except_declared":
        kinds = sorted({DECLARATION_TEXT.get(d["kind"], d["kind"]) for d in declarations})
        return "Clean except declared: nothing was lost beyond what the source declares (" + "; ".join(kinds) + ")."
    causes = sorted({_cause_text(r) for r in (damage or [r for r in records if not r["declared"]])})
    if state == "lossy":
        top = "" if lost["hi"] is None else f", at most {_plain(lost['hi'])}"
        return f"Lossy: at least {_plain(lost['lo'])} events lost{top} (" + "; ".join(causes) + ")."
    if not causes:
        return "Unproven: no event is known lost, and nothing in the source proves that none was."
    return "Unproven: no event is known lost, but completeness is not proven (" + "; ".join(causes) + ")."


def ledger_section(ledger):
    """The receipt's ledger section for a ledger: state, events lost, declarations, records and why."""
    if ledger is None:
        return {"state": "none", "events_lost": None, "declarations": [], "records": [], "damage": [], "anomalies": [],
                "why": _why("none", None, [], [], [])}
    d = ledger.to_dict()
    decl = d.get("declarations", [])
    declared = {tuple(x["id"]) for x in decl}
    records = []
    for incident in d.get("incidents", []):
        iid = tuple(incident["id"])
        for w in incident["witnesses"]:
            r = w["record"]
            records.append({"stage": r["stage"], "cause": r["cause"], "events": _interval(*r["events"]), "bytes": r["bytes"],
                            "words": r["words"], "frames": r["frames"], "packets": r["packets"], "first_offset": r["first_offset"],
                            "incident": list(iid), "declared": iid in declared})
    declarations = [dict({k: v for k, v in x.items() if k != "id"}, incident=list(x["id"])) for x in decl]
    anomalies = [{"stage": a["stage"], "name": a["name"], "count": a["count"]} for a in d.get("anomalies", [])]
    lost = ledger.events_lost
    state = ("clean" if ledger.is_clean else "clean_except_declared" if ledger.clean_except_declared
             else "lossy" if lost.lo > 0 else "unproven")
    damage = [r for r in records if not r["declared"] and (r["stage"], r["cause"]) != ("Io", "Unknown")]
    lost = _interval(lost.lo, lost.hi)
    return {"state": state, "events_lost": lost, "declarations": declarations, "records": records, "damage": damage,
            "anomalies": anomalies, "why": _why(state, lost, declarations, damage, records)}


def chain_section(ledgers):
    """One entry per ledger in a loss chain: hop, state, events lost and why."""
    out = []
    for i, l in enumerate(ledgers):
        sec = ledger_section(l)
        out.append({"hop": i + 1, "state": sec["state"], "events_lost": sec["events_lost"], "why": sec["why"]})
    return out


def _chain_text(chain):
    bad = [h for h in chain if h["state"] not in ("clean", "clean_except_declared")]
    if not chain:
        return ""
    return (f" Upstream: the file carries {len(chain)} conversion hop(s) of input_loss_ledger"
            + (", " + "; ".join(f"hop {h['hop']}: {h['why']}" for h in bad) if bad else ", none recording loss") + ".")


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, os.PathLike):
        return os.fspath(v)
    if isinstance(v, bytes):
        return v.hex()
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return repr(v)


def _sdk():
    return {"version": _ue.__version__, "python": platform.python_version(), "platform": sys.platform, "machine": platform.machine()}


class _Ctx:
    def __init__(self, tool):
        self.tool, self.inputs, self.inferred, self.outputs, self.ledger = tool, {}, {}, {}, None
        self.phases, self.explain = {}, ""
        self.requested_bytes, self.windows, self.covered, self.stops = None, None, None, []

    def infer(self, name, value, source, why, basis=None, candidates=None, settled=True):
        self.inferred[name] = {"value": _jsonable(value), "source": source, "basis": basis or source, "why": why,
                               "candidates": _jsonable(candidates or []), "settled": settled}

    def phase(self, name, t0):
        self.phases[name] = round(time.perf_counter() - t0, 6)

    def coverage(self, section):
        if self.covered is not None:
            return self.covered
        if self.tool not in DELIVERING or section["state"] == "none":
            return None
        found = omissions(section) + self.stops
        w = self.windows
        if w is not None and w["delivered"] != w["requested"]:
            found.append(_omission("Represent", "WindowLimit", False, f"{w['delivered']} of {w['requested']} windows kept (max_windows)", w))
        return _coverage(self.requested_bytes, w, found)

    def receipt(self, t0, error=None):
        ledger = ledger_section(self.ledger) if not isinstance(self.ledger, dict) else self.ledger
        cov = None if error is not None else self.coverage(ledger)
        status = "error" if error is not None else "partial" if cov is not None and not cov["complete"] else "ok"
        if error is not None:
            explain = f"{self.tool} failed ({error.type}): {error.message}" + (f" {error.hint}" if error.hint else "")
            err = {"type": error.type, "message": error.message, "hint": error.hint, "next": _jsonable(error.next)}
        else:
            explain, err = self.explain or f"{self.tool} finished.", None
            if status == "partial":
                explain = f"PARTIAL: {cov['why']}. " + explain
        return {"schema": SCHEMA, "version": VERSION, "tool": self.tool, "ok": status == "ok", "status": status, "coverage": cov,
                "inputs": _jsonable(self.inputs), "inferred": self.inferred, "outputs": _jsonable(self.outputs) if error is None else {},
                "ledger": ledger, "timings": {"total_s": round(time.perf_counter() - t0, 6), "phases": self.phases}, "explain": explain,
                "error": err, "sdk": _sdk()}


def _coverage(req, windows, found):
    missing = [o for o in found if not o["requested"]]
    undecoded = sum(o["bytes"] for o in missing)
    lo = sum(o["events"]["lo"] for o in missing)
    his = [o["events"]["hi"] for o in missing]
    cov = {"unit": "bytes", "requested": req, "delivered": None if req is None else max(req - undecoded, 0), "undecoded": undecoded,
           "windows": windows, "events_omitted": _interval(lo, None if None in his else sum(his)), "omissions": found, "complete": not missing}
    kept = [o["why"] for o in found if o["requested"]]
    cov["why"] = ("everything requested was delivered" + (f" ({'; '.join(kept)})" if kept else "") if cov["complete"]
                  else "; ".join(o["why"] for o in missing))
    return cov


def _classify(e):
    if isinstance(e, AgentError):
        return e
    msg = f"{e}"
    if isinstance(e, FileNotFoundError):
        return AgentError("not_found", msg)
    if isinstance(e, _ue.WriteError):
        return AgentError("write_failed", msg)
    if isinstance(e, _ue.ReadError):
        if re.search(r"not declared|neither a 'format'|does not declare|unknown format|not a recogni|no reader", msg):
            return AgentError("unknown_format", msg, "pass format=, chip= or geometry= as the message names")
        return AgentError("damaged", msg, "diagnose(path) reports what is wrong and what each recovery mode keeps",
                          {"tool": "diagnose"})
    if isinstance(e, ImportError) or "needs libhdf5" in msg:
        return AgentError("missing_dependency", msg)
    if isinstance(e, ValueError) and "cannot be encoded" in msg:
        return AgentError("unrepresentable", msg)
    if isinstance(e, (ValueError, TypeError, KeyError)):
        return AgentError("bad_argument", f"{type(e).__name__}: {msg}")
    return AgentError("internal", f"{type(e).__name__}: {msg}")


def _tool(name):
    def wrap(fn):
        sig = _inspect.signature(fn)
        params = list(sig.parameters.values())[1:]
        public = sig.replace(parameters=params)

        @functools.wraps(fn)
        def run(*args, **kwargs):
            t0 = time.perf_counter()
            ctx = _Ctx(name)
            try:
                try:
                    bound = public.bind(*args, **kwargs)
                except TypeError as e:
                    raise AgentError("bad_argument", f"{name}: {e}")
                bound.apply_defaults()
                ctx.inputs = dict(bound.arguments)
                value = fn(ctx, *bound.args, **bound.kwargs)
            except Exception as e:
                return Result(None, ctx.receipt(t0, _classify(e)))
            return Result(value, ctx.receipt(t0))
        run.__signature__ = public
        return run
    return wrap


def _file(path):
    p = os.fspath(path)
    if not os.path.exists(p):
        raise AgentError("not_found", f"{p}: no such file")
    if os.path.isdir(p):
        raise AgentError("bad_argument", f"{p} is a directory; pass one recording")
    return p


def _readers():
    return [f for f in _ue.formats() if f["role"] == "read"]


def _format_evidence(path):
    with open(path, "rb") as f:
        head = f.read(64)
    for f in _readers():
        for m in f["magic"]:
            if m and head.startswith(m):
                return "header", "signature", f"the file starts with the {f['name']} signature {m!r}", []
    ext = Path(path).suffix.lower().lstrip(".")
    if head.startswith(b"%"):
        return "header", "raw_header", f"the file starts with a Prophesee '%' text header (extension .{ext})", []
    names = [f["name"] for f in _readers() if ext in f["extensions"]]
    return "inferred", "extension", f"no signature matched; the extension .{ext} names {', '.join(names) or 'no reader'}", names


def _path_tokens(path):
    return {re.sub(r"[^a-z0-9]", "", part.lower()) for part in Path(path).parts}


def _trial(path, opts):
    try:
        rec = _ue.open(path, **opts)
        with rec.stream(n_events=TRIAL_EVENTS) as st:
            a = next(iter(st), None)
        a = np.asarray(a) if a is not None else np.zeros(0, _ue.EVENT_DTYPE)
        w, h = rec.geometry or (0, 0)
        fits = len(a) > 0 and int(a["x"].max()) < w and int(a["y"].max()) < h
        back = int(np.count_nonzero(np.diff(a["t"]) < 0)) if len(a) > 1 else 0
        return {"opts": opts, "ok": fits, "events": len(a), "geometry": [w, h], "backward": back, "error": None}
    except Exception as e:
        return {"opts": opts, "ok": False, "events": 0, "geometry": None, "backward": None, "error": f"{e}".replace(OPEN_PLAN_HINT, "")}


def _candidates(path, msg):
    chips = re.findall(r"chip='(\w+)'", msg)
    if chips:
        return [{"chip": c} for c in chips]
    ext = Path(path).suffix.lower().lstrip(".")
    return [{"format": f["name"]} for f in _readers() if ext in f["extensions"] and not any(f["magic"])
            and f["name"] not in ("raw", "dat", "csv")]


def _open(ctx, path, given=None):
    given = {k: v for k, v in (given or {}).items() if v is not None}
    asked = set(given)
    path = _file(path)
    ctx.requested_bytes = os.path.getsize(path)
    source, basis, why, names = _format_evidence(path)
    t0 = time.perf_counter()
    try:
        rec = _ue.open(path, **given)
    except _ue.ReadError as e:
        msg = f"{e}".replace(OPEN_PLAN_HINT, "")
        cands = [c for c in _candidates(path, msg) if not set(c) & set(given)]
        if not cands:
            raise
        trials = []
        for c in cands:
            t = _trial(path, {**given, **c})
            if not t["ok"] and "geometry=(width,height)" in (t["error"] or "") and "geometry" not in given:
                trials += [_trial(path, {**given, **c, "geometry": g}) for g in SENSOR_GEOMETRIES]
            else:
                trials.append(t)
        good = [t for t in trials if t["ok"]]
        tokens = _path_tokens(path)
        named = [t for t in good if any(re.sub(r"[^a-z0-9]", "", str(v).lower()) in tokens
                                        for k, v in t["opts"].items() if k not in given)]
        tried = "; ".join(f"{_opt_text(t['opts'], given)}: " + ("decodes" if t["ok"] else (t["error"] or "pixels outside its geometry"))
                          for t in trials)
        listed = [{"options": {k: v for k, v in t["opts"].items() if k not in given}, "decodes": t["ok"],
                   "refused": None if t["ok"] else (t["error"] or "pixels outside its geometry")[:200]} for t in trials]
        if len(good) != 1:
            options = sorted((t["opts"] for t in good), key=lambda o: o not in [t["opts"] for t in named])
            hint = "pass one of the options that decodes it" + (
                f"; the path names {_opt_text(named[0]['opts'], given)}, which the file itself cannot confirm" if len(named) == 1 else "")
            raise AgentError("ambiguous", f"{path}: this file cannot settle how to read it ({msg}). Tried: {tried}", hint,
                             {"options": options, "candidates": listed})
        pick = good[0]
        for k in set(pick["opts"]) - set(given):
            ctx.infer(k, pick["opts"][k], "inferred", f"the only option the reader accepts ({tried})", "trial_decode", listed)
        given = pick["opts"]
        rec = _ue.open(path, **given)
    ctx.phase("open", t0)
    for k in sorted(asked - {"format"}):
        ctx.infer(k, given[k], "caller", f"the caller passed {k}={given[k]!r}")
    if "format" in asked:
        ctx.infer("format", rec.format, "caller", f"the caller passed format={given['format']!r}")
    elif "format" in given:
        ctx.inferred["format"]["value"] = rec.format
    else:
        ctx.infer("format", rec.format, source, why, basis, [{"format": n} for n in names] or [{"format": rec.format}])
    for k, v in dict(rec.header).items():
        if "chip" in k.lower() and "chip" not in ctx.inferred:
            ctx.infer("chip", v, "header", f"header field '{k}'")
    return rec, given


def _opt_text(opts, given):
    return ", ".join(f"{k}={opts[k]!r}" for k in opts if k not in given)


def _stored_geometry(rec):
    for k, v in dict(rec.header).items():
        if k.lower().split(".")[-1] in GEOMETRY_KEYS or "width=" in str(v).lower():
            return f"header field '{k}'"
    for s in rec.streams:
        if any(str(k).lower() in GEOMETRY_KEYS for k in (s if isinstance(s, dict) else {})):
            return "the stream description"
    if rec.format in SELF_DESCRIBING:
        return f"the {rec.format} container"
    return None


def _geometry(ctx, rec, data_max=None, need=False):
    g = rec.geometry
    if g is not None:
        w, h = int(g[0]), int(g[1])
        if "geometry" in ctx.inferred and ctx.inferred["geometry"]["source"] in ("caller", "inferred"):
            return w, h
        where = _stored_geometry(rec)
        tried = [k for k in ("chip", "format") if ctx.inferred.get(k, {}).get("basis") == "trial_decode"]
        if where:
            ctx.infer("geometry", [w, h], "header", f"{where} gives {w}x{h}")
        elif tried:
            ctx.infer("geometry", None, "inferred", f"cannot be settled from this file: it stores no geometry, and {w}x{h} is the {rec.format} reader's "
                      f"geometry for the {tried[0]} {ctx.inferred[tried[0]]['value']!r} that a trial decode chose, which the file does not name",
                      "trial_decode", [{"geometry": [w, h], tried[0]: ctx.inferred[tried[0]]["value"]}], False)
            if need:
                raise AgentError("ambiguous", f"the file names no {tried[0]} and stores no geometry; a trial decode reads it as {w}x{h}",
                                 f"pass {tried[0]}= or geometry=(width, height)", {"options": [{"geometry": [w, h]}]})
            return None
        else:
            chosen = {k: ctx.inferred[k]["value"] for k in ("chip", "format") if k in ctx.inferred}
            ctx.infer("geometry", [w, h], "default", f"the file stores no geometry; the {rec.format} reader's fixed geometry for {chosen} is {w}x{h}",
                      "format_rule")
        return w, h
    if data_max is None:
        raise AgentError("ambiguous", "the file declares no geometry and none was read yet", "pass geometry=(width, height)",
                         {"options": [{"geometry": list(s)} for s in SENSOR_GEOMETRIES]})
    ext = [int(data_max[0]) + 1, int(data_max[1]) + 1]
    fits = [list(s) for s in SENSOR_GEOMETRIES if s[0] >= ext[0] and s[1] >= ext[1]]
    ctx.infer("geometry", None, "inferred", f"cannot be settled from this file: it declares no geometry, and the occupied extent "
              f"{ext[0]}x{ext[1]} is not a sensor size; known sensors that hold it: {', '.join(f'{a}x{b}' for a, b in fits) or 'none'}",
              "statistics", [{"geometry": f} for f in fits] or [{"geometry": ext}], False)
    if need:
        raise AgentError("ambiguous", f"the file declares no geometry; the occupied extent is {ext[0]}x{ext[1]}",
                         "pass geometry=(width, height) of the sensor", {"options": [{"geometry": f} for f in fits] or [{"geometry": ext}]})
    return None


def _sensor(rec):
    header = dict(rec.header)
    for k in SENSOR_KEYS:
        if header.get(k):
            return header[k], f"header field '{k}'"
    return None, "the file names no sensor"


def _scan(rec, fingerprint=False):
    n = on = back = 0
    t_first = t_last = prev = None
    xmax = ymax = -1
    h = hashlib.sha256() if fingerprint else None
    with rec.stream(n_events=CHUNK) as st:
        for chunk in st:
            a = np.asarray(chunk)
            if len(a) == 0:
                continue
            t = a["t"]
            if t_first is None:
                t_first = int(t[0])
            back += int(np.count_nonzero(np.diff(t) < 0)) + int(prev is not None and int(t[0]) < prev)
            prev = t_last = int(t[-1])
            n += len(a)
            on += int(np.count_nonzero(a["p"] > 0))
            xmax, ymax = max(xmax, int(a["x"].max())), max(ymax, int(a["y"].max()))
            if h is not None:
                h.update(_packed(a, t_first).tobytes())
        ledger = st.ledger()
    return {"events": n, "on": on, "backward": back, "t_first": t_first, "t_last": t_last, "max": (xmax, ymax),
            "sha256": h.hexdigest() if h is not None else None, "ledger": ledger}


def _packed(a, t0):
    out = np.empty(len(a["t"]), PACKED)
    out["t"] = np.asarray(a["t"], np.int64) - t0
    out["x"], out["y"], out["p"] = a["x"], a["y"], np.asarray(a["p"]) > 0
    return out


def _sha(cols, t0=0):
    return hashlib.sha256(_packed(cols, t0).tobytes()).hexdigest()


def _open_kwargs(format=None, chip=None, stream=None, geometry=None):
    return {"format": format, "chip": chip, "stream": stream, "geometry": None if geometry is None else tuple(geometry)}


@_tool("inspect")
def inspect(ctx, path, *, fingerprint=True, format=None, chip=None, stream=None, geometry=None):
    """A file's format, sensor, geometry, duration, exact event count, loss ledger and fingerprint; ``value`` is the outputs dict."""
    rec, opts = _open(ctx, path, _open_kwargs(format, chip, stream, geometry))
    t0 = time.perf_counter()
    s = _scan(rec, fingerprint)
    ctx.phase("scan", t0)
    ctx.ledger = s["ledger"]
    g = _geometry(ctx, rec, s["max"])
    geometry = None if g is None else [int(g[0]), int(g[1])]
    w, h = g or (s["max"][0] + 1, s["max"][1] + 1)
    sensor, sensor_from = _sensor(rec)
    ctx.infer("sensor", sensor, "header" if sensor else "default", sensor_from)
    ctx.infer("time_base", rec.time_base, "default", "the SDK default: RAW time starts at its first TIME_HIGH; other formats keep their stored times")
    lost = s["ledger"].events_lost
    n = s["events"]
    duration = None if n == 0 else s["t_last"] - s["t_first"]
    ctx.outputs = {"path": os.path.abspath(path), "format": rec.format, "geometry": geometry,
                   "occupied_extent": None if n == 0 else [int(s["max"][0]) + 1, int(s["max"][1]) + 1], "sensor": sensor,
                   "time_unit": rec.time_unit, "time_base": rec.time_base, "t_first": s["t_first"], "t_last": s["t_last"],
                   "duration": duration, "events": n, "events_on": s["on"],
                   "event_count_bound": _interval(n + lost.lo, None if lost.hi is None else n + lost.hi),
                   "backward_steps": s["backward"], "file_bytes": rec.file_size, "streams": [_jsonable(x) for x in rec.streams],
                   "header": dict(rec.header), "open_options": opts, "input_loss_chain": chain_section(rec.input_loss_chain),
                   "fingerprint": None if not fingerprint else {"sha256": s["sha256"], "events": n,
                                                                "record": "t - t_first i64, x u16, y u16, p u8 (0/1); little endian, packed, in file order"}}
    section = ledger_section(s["ledger"])
    secs = "" if duration is None else f" over {duration / (1e6 if rec.time_unit == 'us' else 1e9):.3f} s"
    shape = f"{w}x{h}" if geometry else f"geometry not stored (events occupy {w}x{h})"
    ctx.explain = (f"{rec.format} file, {shape}" + (f", sensor {sensor}" if sensor else "") + f", {_plain(n)} events{secs}. "
                   + section["why"] + _chain_text(ctx.outputs["input_loss_chain"]))
    return ctx.outputs


def _strip_paths(text):
    return re.sub(r"\S*[/\\]\S*|\S+\.[a-z][a-z0-9]{0,5}\b", " ", text)


def _classes(text):
    out = []
    for name, keys in TASKS:
        hit = next((k for k in keys if k in text), None)
        if hit:
            out.append((name, hit))
    return out


_LEAD = r"(?:an?\s+|the\s+)?"
_JOIN = r"\s*(?:,\s*(?:and\s+|or\s+)?|\band/or\b|\band\b|\bor\b|\bplus\b|&|\+)\s*"


def _targets(text, joined=False):
    alt = "|".join(re.escape(n) for n in _writer_names())
    found, choice = [], False
    for m in re.finditer(rf"\b(?:to|into|as)\s+{_LEAD}({alt})\b((?:{_JOIN}{_LEAD}(?:{alt})\b)*)", text):
        found += [m.group(1), *re.findall(rf"\b({alt})\b", m.group(2))]
        choice |= bool(re.search(r"\bor\b|/", m.group(2)))
    return (found, choice) if joined else found


def _join_names(text):
    alt = "|".join(re.escape(n) for n in _writer_names())
    return re.sub(rf"\b({alt})\s*/\s*(?=(?:{alt})\b)", r"\1 or ", text)


def _request(task):
    text = _strip_paths(_join_names((task or "").lower()))
    steps = [s.strip() for s in re.split(r"\bthen\b|;|\band also\b", text) if s.strip()]
    if len(steps) > 1:
        raise AgentError("ambiguous", f"the task asks for {len(steps)} steps ({' | '.join(steps)}); a plan covers one operation",
                         "call open_plan once per step",
                         {"candidates": [{"step": s, "operations": [n for n, _ in _classes(s)] or ["read"], "targets": _targets(s)} for s in steps]})
    classes = _classes(text)
    if len(classes) > 1:
        raise AgentError("ambiguous", "the task names several operations: " + ", ".join(f"{n} ('{k}')" for n, k in classes),
                         "restate the task with one operation", {"candidates": [{"operation": n, "matched": k} for n, k in classes]})
    name, key = classes[0] if classes else ("read", None)
    target = None
    if name == "convert":
        if re.search(r"\bsame\b|\blike\b|\bmatch", text):
            raise AgentError("ambiguous", "the task names its target by reference to another file; the sentence does not say which format",
                             "name the target format", {"candidates": [{"operation": "convert", "target": f} for f in _writer_primary()]})
        found, choice = _targets(text, joined=True)
        said = list(dict.fromkeys(found))
        if len(said) > 1:
            how = "one of them ('or')" if choice else "every one of them ('and')"
            raise AgentError("ambiguous", f"the task names several targets ({', '.join(said)}) and asks for {how}; a plan covers one target",
                             "name the one target" if choice else "call open_plan once per target",
                             {"candidates": [{"operation": "convert", "target": f, "wanted": "one_of" if choice else "all_of"} for f in said]})
        if not said:
            named = [f for f in _writer_names() if re.search(rf"\b{re.escape(f)}\b", text)]
            raise AgentError("ambiguous", "the task names no target format after 'to', 'into' or 'as'"
                             + (f" (it mentions {', '.join(named)})" if named else ""), "name the target format",
                             {"candidates": [{"operation": "convert", "target": f} for f in (named or _writer_primary())]})
        target = said[0]
    return {"operation": name, "matched": key, "target": target, "text": text}


def _window(text):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(ms|us|µs|s)\b", text or "")
    if not m:
        return None
    v, unit = float(m.group(1)), m.group(2)
    return int(v * {"ms": 1_000, "us": 1, "µs": 1, "s": 1_000_000}[unit]), m.group(0)


def _bins(text):
    m = re.search(r"(\d+)\s*(?:time\s*)?bins?\b", text or "")
    return (int(m.group(1)), m.group(0)) if m else None


def _verdicts(section, operation):
    out = []
    for r in section["records"]:
        ev = r["events"]
        if r["declared"]:
            verdict, why = "irrelevant", "a declared boundary of the source; every event in the file is delivered"
        elif (r["stage"], r["cause"]) == ("Io", "Unknown"):
            verdict, why = "unknown", "the file cannot prove its end; events after it, if any, cannot be counted"
        elif operation == "convert":
            verdict, why = "invalidates", "a conversion promises the input's events, and these were not all decoded"
        elif ev["hi"] is not None:
            verdict, why = "bounded", f"between {ev['lo']} and {ev['hi']} events"
        elif ev["lo"] > 0:
            verdict, why = "estimated", f"at least {ev['lo']} events, no upper bound"
        else:
            verdict, why = "unknown", "no event count can be derived for this loss"
        out.append({"stage": r["stage"], "cause": r["cause"], "declared": r["declared"], "events": ev, "verdict": verdict, "why": why})
    return out


def _completeness(section):
    if section["damage"]:
        acquisition = "incomplete"
    elif any((r["stage"], r["cause"]) == ("Io", "Unknown") and not r["declared"] for r in section["records"]):
        acquisition = "unproven"
    elif section["declarations"]:
        acquisition = "declared_boundary"
    else:
        acquisition = "complete"
    decode = [r for r in section["damage"] if r["stage"] != "Io"]
    fidelity = "exact" if not decode else "lossy" if any(r["events"]["lo"] > 0 for r in decode) else "unknown"
    return acquisition, fidelity


def _forward(opts, convert=False):
    out = {}
    for k in ("format", "chip", "stream", "geometry"):
        v = opts.get(k)
        if v is not None:
            out["input_format" if convert and k == "format" else k] = list(v) if k == "geometry" else v
    return out


@_tool("open_plan")
def open_plan(ctx, path, task="", *, format=None, chip=None, stream=None, geometry=None):
    """The plan for a one-sentence ``task``: reader route, representation, consumer, code and the next call."""
    req = _request(task)
    name, key = req["operation"], req["matched"]
    ctx.infer("task_class", name, "caller" if key else "default",
              f"the task text contains '{key}'" if key else "no task keyword matched; a plain read", "task_text" if key else None)
    if req["target"]:
        ctx.infer("out_format", req["target"], "caller", f"the task text names {req['target']} after 'to', 'into' or 'as'", "task_text")
    rec, opts = _open(ctx, path, _open_kwargs(format, chip, stream, geometry))
    t0 = time.perf_counter()
    s = _scan(rec)
    ctx.phase("scan", t0)
    ctx.ledger = s["ledger"]
    g = _geometry(ctx, rec, s["max"], need=name in ("voxel_model", "time_surface", "classify"))
    n = s["events"]
    whole = n * 16 <= WHOLE_READ_BYTES
    route = {"reader": "whole" if whole else "stream",
             "why": f"{_plain(n)} events take {n * 16 / 2**20:.0f} MiB as records; " +
                    (f"that fits the {WHOLE_READ_BYTES >> 20} MiB whole-read budget" if whole else
                     f"over the {WHOLE_READ_BYTES >> 20} MiB whole-read budget, so read in windows")}
    win = _window(req["text"])
    if win:
        ctx.infer("window_us", win[0], "caller", f"the task text says '{win[1]}'", "task_text")
    elif not whole:
        win = (50_000, "50 ms")
        ctx.infer("window_us", win[0], "default", "the file is over the whole-read budget, so the plan reads 50 ms windows")
    p = os.path.abspath(path)
    forward = _forward(opts)
    representation, consumer, nxt, params = None, "numpy", None, {}
    if name == "voxel_model":
        b = _bins(req["text"])
        bins = b[0] if b else 5
        ctx.infer("bins", bins, "caller" if b else "default", f"the task text says '{b[1]}'" if b else "the SDK voxel default (5 bins); match your model's input channels",
                  "task_text" if b else None)
        representation, consumer = {"kind": "voxel_grid", "params": {"bins": bins, "interp": "bilinear", "polarity": "signed"}}, "torch"
    elif name == "time_surface":
        representation = {"kind": "time_surface", "params": {}}
    elif name == "classify":
        representation, consumer = {"kind": "count_image", "params": {"polarity": "split"}}, "torch"
    elif name == "table":
        consumer = "arrow"
    if representation is not None:
        params = dict(representation["params"])
        if win:
            params["window_us"] = win[0]
        nxt = {"tool": "represent", "arguments": {"path": p, "kind": representation["kind"], "params": params, **forward}}
    elif name == "diagnose":
        nxt = {"tool": "diagnose", "arguments": {"path": p, **forward}}
    elif name == "convert" and whole:
        nxt = {"tool": "convert", "arguments": {"path": p, "format": req["target"], **_forward(opts, convert=True)}}
    elif name in ("table", "read") and whole:
        nxt = {"tool": "read", "arguments": {"path": p, "consumer": consumer, **forward}}
    code = {"voxel_model": "ue.represent(ue.read(path), 'voxel', **params)", "time_surface": "ue.represent(ue.read(path), 'time_surface')",
            "classify": "ue.torch.FileDataset(files, representation='event_count')", "table": "pyarrow.table(ue.read(path))",
            "denoise": "ue.ops.denoise_neighbour(ue.read(path))",
            "stream": f"for ev in ue.open(path).stream(delta_t={win[0] if win else 10_000}): ...",
            "visualize": "ue.show(ue.read(path))", "diagnose": "agent.diagnose(path)", "convert": "ue.write(out, ue.read(path), format=fmt)", "read": "ue.read(path)"}[name]
    if not whole and name not in ("stream", "classify"):
        code = f"for ev in ue.open(path).stream(delta_t={win[0]}): ..."
    section = ledger_section(s["ledger"])
    acquisition, fidelity = _completeness(section)
    request = {"operation": name, "target": req["target"] or (representation or {}).get("kind"),
               "parameters": dict(params, **({"consumer": consumer} if nxt and nxt["tool"] == "read" else {}))}
    ctx.outputs = {"request": request, "task_class": name, "matched": key, "route": route, "representation": representation, "consumer": consumer,
                   "geometry": None if g is None else list(g), "time_base": rec.time_base, "window_us": win[0] if win else None,
                   "events": n, "open_options": opts, "code": code, "next": nxt, "loss_verdicts": _verdicts(section, name),
                   "acquisition_completeness": acquisition, "decode_fidelity": fidelity}
    ctx.explain = (f"Task read as '{name}'" + (f" (matched '{key}')" if key else "") + (f", target {req['target']}" if req["target"] else "")
                   + f". {route['why']}. "
                   + (f"Representation {representation['kind']} {representation['params']}, " if representation else "")
                   + f"consumer {consumer}; " + (f"next call: {nxt['tool']}." if nxt else "no single tool call covers this route; use the code.")
                   + f" Acquisition {acquisition}, decode {fidelity}.")
    return ctx.outputs


def _writer_primary():
    return [f["name"] for f in _ue.formats() if f["role"] == "write"]


def _writer_names():
    names = []
    for f in _ue.formats():
        if f["role"] == "write":
            names += [f["name"], *f["aliases"]]
    return sorted(set(names), key=len, reverse=True)


def _out(ctx, path, out, suffix):
    if out is not None:
        return os.fspath(out)
    base = Path(os.environ.get("EVENT_VISION_SDK_AGENT_WORKDIR") or os.getcwd())
    p = base / (Path(path).stem + suffix)
    ctx.infer("out", str(p), "default", "the input's name in the working directory (EVENT_VISION_SDK_AGENT_WORKDIR, else the current directory)")
    if os.path.abspath(p) == os.path.abspath(path):
        raise AgentError("bad_argument", f"{p} is the input file", "pass out=")
    return str(p)


def _read(ctx, path, opts_given):
    rec, opts = _open(ctx, path, opts_given)
    t0 = time.perf_counter()
    ev = rec.read(layout="soa")
    ctx.infer("layout", "soa", "default", "the agent reads struct-of-arrays columns; the values are the same in any layout")
    ctx.infer("time_base", rec.time_base, "default", "the SDK default: RAW time starts at its first TIME_HIGH; other formats keep their stored times")
    ctx.phase("read", t0)
    ctx.ledger = ev.ledger
    return rec, opts, ev


def _require(module, extra):
    try:
        return __import__(module)
    except ImportError as e:
        raise AgentError("missing_dependency", f"{module} is not installed: {e}", f"pip install 'event-vision-sdk[{extra}]'")


@_tool("read")
def read(ctx, path, consumer="numpy", *, out=None, format=None, chip=None, stream=None, geometry=None):
    """Decode every event of a file for a ``consumer`` (numpy, arrow, torch or events); ``out=`` saves the result."""
    if consumer not in CONSUMERS:
        raise AgentError("bad_argument", f"consumer must be one of {', '.join(CONSUMERS)}, not {consumer!r}")
    rec, opts, ev = _read(ctx, path, _open_kwargs(format, chip, stream, geometry))
    g = _geometry(ctx, rec, (int(ev.x.max()) if len(ev) else 0, int(ev.y.max()) if len(ev) else 0))
    w, h = g or (None, None)
    cols = {"t": np.asarray(ev.t), "x": np.asarray(ev.x), "y": np.asarray(ev.y), "p": np.asarray(ev.p)}
    t0 = time.perf_counter()
    source = _sha(cols)
    columns = {c: str(v.dtype) for c, v in cols.items()}
    ctx.phase("hash", t0)
    t0 = time.perf_counter()
    if consumer == "numpy":
        value = cols
        back = cols
    elif consumer == "events":
        value = ev
        back = cols
    elif consumer == "arrow":
        pa = _require("pyarrow", "pyarrow")
        value = pa.table(ev)
        back = {c: value.column(c).to_numpy() for c in ("t", "x", "y", "p")}
    else:
        _require("torch", "torch")
        cols = None
        value = _ue.torch.take(ev)
        back = {c: value[c].numpy() for c in ("t", "x", "y", "p")}
    ctx.phase("consumer", t0)
    held = _sha(back)
    if held != source:
        raise AgentError("internal", f"the {consumer} value differs from the decoded events")
    saved = None
    if out is not None or _mcp_out():
        target = _out(ctx, path, out, {"numpy": ".npz", "events": ".npz", "arrow": ".arrow", "torch": ".pt"}[consumer])
        saved = _save(value if consumer != "events" else cols, consumer, target, g)
    ctx.outputs = {"consumer": consumer, "events": len(ev), "geometry": None if g is None else [w, h], "time_unit": ev.time_unit,
                   "columns": columns, "sha256": source, "consumer_sha256": held,
                   "open_options": opts, "saved": saved, "input_loss_chain": chain_section(ev.input_loss_chain)}
    ctx.explain = (f"Read {_plain(len(ev))} events ({rec.format}, " + (f"{w}x{h}" if g else "geometry not stored") + f") into {consumer}; the {consumer} value holds exactly "
                   f"the decoded events (sha256 {source[:12]}). " + ledger_section(ev.ledger)["why"] + _chain_text(ctx.outputs["input_loss_chain"]))
    return value


def _mcp_out():
    return os.environ.get("EVENT_VISION_SDK_AGENT_SAVE") == "1"


def _save(value, consumer, target, geometry):
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    if consumer in ("numpy", "events"):
        with open(target, "wb") as f:
            np.savez(f, **({} if geometry is None else {"geometry": np.asarray(geometry)}), **value)
    elif consumer == "arrow":
        import pyarrow as pa
        with pa.OSFile(target, "wb") as sink, pa.ipc.new_file(sink, value.schema) as w:
            w.write_table(value)
    elif consumer == "torch":
        import torch
        torch.save(value, target)
    else:
        np.save(target, value)
    return {"path": os.path.abspath(target), "bytes": os.path.getsize(target)}


@_tool("represent")
def represent(ctx, path, kind="voxel_grid", params=None, *, out=None, max_windows=MAX_WINDOWS, format=None, chip=None, stream=None, geometry=None):
    """A file's representation ``kind`` (default ``voxel_grid``); ``value`` is the array."""
    if kind not in KINDS:
        raise AgentError("bad_argument", f"kind must be one of {', '.join(sorted(KINDS))}, not {kind!r}")
    kind = KINDS[kind]
    params = dict(params or {})
    window_us = params.pop("window_us", None)
    rec, opts = _open(ctx, path, _open_kwargs(format, chip, stream, geometry))
    w, h = _geometry(ctx, rec, need=True)
    t0 = time.perf_counter()
    if window_us is None:
        ev = rec.read(layout="soa")
        ctx.phase("read", t0)
        ledger = ev.ledger
        t0 = time.perf_counter()
        array, report = _ue.represent(ev, kind, geometry=(w, h), ledger=ledger, report=True, **params)
        windows = {"window_us": None, "seen": 1, "kept": 1}
        n = len(ev)
    else:
        arrays, seen, n = [], 0, 0
        report = {}
        with rec.stream(delta_t=int(window_us)) as st:
            for chunk in st:
                seen += 1
                n += len(chunk)
                if len(arrays) < max_windows:
                    a, r = _ue.represent(chunk, kind, geometry=(w, h), report=True, **params)
                    arrays.append(a)
                    for k, v in r.items():
                        report[k] = report.get(k, 0) + v
            ledger = st.ledger()
        array = np.stack(arrays) if arrays else np.zeros((0,), np.float32)
        windows = {"window_us": int(window_us), "seen": seen, "kept": len(arrays)}
        ctx.windows = {"requested": seen, "delivered": len(arrays)}
    ctx.phase("represent", t0)
    ctx.ledger = ledger
    saved = None
    if out is not None or _mcp_out():
        saved = _save(array, "array", _out(ctx, path, out, f".{kind}.npy"), (w, h))
    ctx.outputs = {"kind": kind, "params": params, "shape": list(array.shape), "dtype": str(array.dtype), "events": n,
                   "nonzero": int(np.count_nonzero(array)), "sum": float(array.sum(dtype=np.float64)), "report": report,
                   "windows": windows, "geometry": [w, h], "sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
                   "open_options": opts, "saved": saved}
    cut = "" if windows["kept"] == windows["seen"] else f" (first {windows['kept']} of {windows['seen']} windows kept; raise max_windows for more)"
    ctx.explain = (f"{kind} of {_plain(n)} events from {rec.format} {w}x{h}: shape {tuple(array.shape)}{cut}. "
                   + ledger_section(ledger)["why"])
    return array


def _writer_ext(fmt):
    if fmt in RAW_WRITERS:
        return ".raw"
    for f in _ue.formats():
        if f["role"] == "write" and (f["name"] == fmt or fmt in f["aliases"]):
            return "." + (f["extensions"][0] if f["extensions"] else {"aedat2": "aedat", "aedat3": "aedat", "ros2": "mcap"}.get(f["name"], f["name"]))
    raise AgentError("bad_argument", f"no writer for {fmt!r}; writers: {', '.join(_writer_names())}")


def _carries_header(fmt):
    return any(f["role"] == "write" and (f["name"] == fmt or fmt in f["aliases"]) and f.get("carries_header", True) for f in _ue.formats())


def _writers_with_header():
    return [f["name"] for f in _ue.formats() if f["role"] == "write" and f.get("carries_header", True)]


def _proof_read(path, rec_format, opts):
    tb = {"time_base": "absolute"} if rec_format in RAW_FORMATS else {}
    return _ue.read(path, layout="soa", **opts, **tb)


@_tool("convert")
def convert(ctx, path, format, *, out=None, allow_loss=False, rebase_time=False, input_format=None, chip=None, stream=None, geometry=None):
    """Convert a file to ``format``; the output is re-read and compared by count and sha256, and damaged input is refused unless ``allow_loss``.
    ``value`` is the output path.
    """
    fmt = format.lower()
    ext = _writer_ext(fmt)
    rec, opts = _open(ctx, path, _open_kwargs(input_format, chip, stream, geometry))
    t0 = time.perf_counter()
    ev = _proof_read(path, rec.format, opts)
    ctx.phase("read", t0)
    ctx.ledger = ev.ledger
    src = ledger_section(ev.ledger)
    uncertain = [r for r in src["damage"] if (r["stage"], r["cause"]) == ("Capture", "Unknown") and r["events"]["lo"] == 0]
    if (len(src["damage"]) > len(uncertain) or src["state"] == "lossy") and not allow_loss:
        raise AgentError("loss_refused", f"the input's ledger records damage ({src['why']}); the converted file would look whole",
                         "pass allow_loss=True to convert anyway, with the input ledger kept in the output header where the format has one",
                         {"tool": "diagnose", "arguments": {"path": os.path.abspath(path)}})
    target = _out(ctx, path, out, ext)
    t = np.asarray(ev.t)
    shift = int(t[0]) if rebase_time and len(t) else 0
    events = _ue.Events.from_arrays(ev.x, ev.y, ev.p, t - shift, ev.geometry, ev.time_unit) if shift else ev
    t0 = time.perf_counter()
    chain = ev._loss_chain_json()
    carry = chain is not None
    room = _carries_header(fmt)
    declarations = []
    if carry and not room:
        if not allow_loss:
            raise AgentError("loss_refused", f"a {fmt} file has no room for the input's loss ledger ({src['why']}); the converted file would look whole",
                             "write a format that keeps input_loss_ledger (" + ", ".join(_writers_with_header()) + "), or pass allow_loss=True "
                             "to drop the ledger, declared in the receipt",
                             {"tool": "convert", "arguments": {"path": os.path.abspath(path), "format": "npz"}})
        declarations.append({"kind": "input_ledger_dropped", "format": fmt, "input_state": src["state"],
                             "why": f"a {fmt} file has no header; the caller passed allow_loss=True"})
    header = {"converted_from": os.path.abspath(path)} if room else {}
    if carry and room:
        header["input_loss_ledger"] = chain
    try:
        _ue.write(target, events, format=fmt, header=header)
    except ValueError as e:
        if "cannot be encoded" in f"{e}" and not rebase_time:
            raise AgentError("unrepresentable", f"{e}: the times ({int(t[0]) if len(t) else 0} ...) do not fit {fmt}",
                             "pass rebase_time=True to start times at 0; the receipt records the shift",
                             {"tool": "convert", "arguments": {"path": os.path.abspath(path), "format": fmt, "rebase_time": True}})
        raise
    ctx.phase("write", t0)
    t0 = time.perf_counter()
    try:
        reopened, given_back = _ue.open(target), {}
    except _ue.ReadError as e:
        if "geometry" not in f"{e}":
            raise
        given_back = {"geometry": tuple(ev.geometry)}
        reopened = _ue.open(target, **given_back)
    back = _proof_read(target, reopened.format, given_back)
    kept = reopened.input_loss_chain
    want = list(ev.input_loss_chain) + [ev.ledger] if carry else []
    carried = None
    if carry and room:
        same = len(kept) == len(want) and all(a == b for a, b in zip(kept, want))
        carried = {"key": "input_loss_ledger", "round_trip": same, "input_state": src["state"], "hops": len(want)}
        if not same:
            raise AgentError("write_failed", f"the {fmt} output does not carry the input's loss ledger back", None,
                             {"tool": "ledger", "arguments": {"path": os.path.abspath(path)}})
    ctx.phase("verify", t0)
    a = {"t": t - shift, "x": np.asarray(ev.x), "y": np.asarray(ev.y), "p": np.asarray(ev.p)}
    b = {"t": np.asarray(back.t), "x": np.asarray(back.x), "y": np.asarray(back.y), "p": np.asarray(back.p)}
    sa, sb = _sha(a), _sha(b)
    equal = len(ev) == len(back) and sa == sb
    out_section = ledger_section(back.ledger)
    if uncertain:
        ctx.stops.append(_omission("Capture", "Unknown", False, "the input declares that its capture cannot be proven complete (Capture/Unknown); "
                                   "the output keeps that witness as the last entry of input_loss_ledger"))
    lossless = equal and not declarations and src["state"] != "lossy" and out_section["state"] != "lossy"
    ctx.outputs = {"out": os.path.abspath(target), "format": fmt, "bytes": os.path.getsize(target), "time_shift": shift,
                   "proof": {"events_in": len(ev), "events_out": len(back), "sha256_in": sa, "sha256_out": sb, "equal": equal,
                             "time_base": "absolute" if rec.format in RAW_FORMATS else rec.time_base,
                             "geometry_in": list(ev.geometry), "geometry_out": list(back.geometry)},
                   "output_ledger": out_section, "input_ledger_carried": carried, "declarations": declarations,
                   "input_loss_chain": chain_section(ev.input_loss_chain), "output_loss_chain": chain_section(kept),
                   "lossless": lossless, "open_options": opts}
    ctx.explain = (f"Converted {_plain(len(ev))} events {rec.format} -> {fmt} ({target}). "
                   + (f"Proof: the output re-reads as {_plain(len(back))} events with equal sha256 over t, x, y, p"
                      if equal else f"NOT EQUAL: {_plain(len(back))} events back, sha256 {sb[:12]} vs {sa[:12]}")
                   + (f", times shifted by -{shift}" if shift else "") + f". Input: {src['why']} Output: {out_section['why']}"
                   + (f" The output header keeps input_loss_ledger, {len(want)} hop(s) oldest first, and it re-reads equal." if carried else "")
                   + (f" The input's loss ledger was dropped: a {fmt} file has no header (allow_loss=True)." if declarations else ""))
    if not equal:
        raise AgentError("internal", ctx.explain)
    return target


def _source(backend):
    rows = {s["scheme"]: s for s in _ue.sources()}
    scheme, _, target = backend.partition(":")
    if scheme not in rows:
        raise AgentError("bad_argument", f"unknown backend {scheme!r}; this install has {', '.join(sorted(rows))}")
    row = rows[scheme]
    if not row["available"]:
        raise AgentError("unavailable", f"{scheme}: {row['why_not']}", None, {"tool": "capture", "arguments": {"backend": "replay:<an EVT 2.1 RAW>"}})
    return scheme, target, row


def _drive(stream, seconds, t_start):
    n = windows = 0
    first = last = None
    stopped = False
    with stream as st:
        for b in st:
            a = np.asarray(b)
            windows += 1
            if len(a):
                n += len(a)
                first = int(a["t"][0]) if first is None else first
                last = int(a["t"][-1])
            if seconds is not None and time.perf_counter() - t_start >= seconds:
                stopped = True
                break
    return n, windows, first, last, stopped


def _replay_source(path):
    p = _file(path)
    try:
        fmt = _ue.open(p).format
    except _ue.ReadError as e:
        fmt = f"not a RAW file ({e})"
    if fmt != "EVT21":
        raise AgentError("unsupported", f"the replay backend serves EVT 2.1 RAW files; this file is {fmt}",
                         "convert it first", {"tool": "convert", "arguments": {"path": os.path.abspath(p), "format": "evt21"}})
    return p


@_tool("capture")
def capture(ctx, backend, seconds=10.0, *, out=None):
    """Record ``seconds`` from a camera or replay backend to a file; ``value`` is the path or ``None``."""
    if not seconds or seconds <= 0:
        raise AgentError("bad_argument", "seconds must be positive")
    scheme, target, row = _source(backend)
    t0 = time.perf_counter()
    rec_path = None
    if scheme in ("replay", "camera", "genx320"):
        rec_path = _out(ctx, target or "capture", out, ".capture.raw")
        if scheme == "replay":
            cam = _ue.live.replay(_replay_source(target), speed=1.0, record=rec_path)
        else:
            cam = _ue.live.Camera(target if scheme == "genx320" else f"/dev/video{target or 0}", record=rec_path)
        n, windows, first, last, stopped = _drive(cam.stream(delta_t=10_000), seconds, t0)
        ledger = cam.stop()
        frames, health = cam.frames, cam.health()
    elif scheme == "synthetic" or not row["live"]:
        rec = _ue.open(backend)
        n, windows, first, last, stopped = _drive(rec.stream(delta_t=10_000), seconds, t0)
        ledger, frames, health = rec.ledger(), None, None
    else:
        raise AgentError("unsupported", f"capture from {scheme}: is not driven from Python in this build", "use the CLI: event_vision_sdk capture --source")
    wall = time.perf_counter() - t0
    ctx.phase("capture", t0)
    if stopped:
        ctx.stops.append(_omission("Capture", "RequestedStop", True, f"stopped after the requested {seconds} s"))
    ctx.ledger = ledger
    span = None if first is None else last - first
    saved = None if rec_path is None or not os.path.exists(rec_path) else {"path": os.path.abspath(rec_path), "bytes": os.path.getsize(rec_path)}
    ctx.outputs = {"backend": backend, "events": n, "windows": windows, "wall_s": round(wall, 6), "sensor_span_us": span,
                   "frames": frames, "health": health, "recorded": saved}
    pace = "" if span is None else f"; {span / 1e6:.3f} s of sensor time in {wall:.3f} s of wall time"
    ctx.explain = (f"Captured {_plain(n)} events from {scheme} in {windows} windows{pace}"
                   + (f"; recorded to {saved['path']}" if saved else "") + ". " + ledger_section(ledger)["why"]
                   )
    return saved["path"] if saved else None


@_tool("replay")
def replay(ctx, path, speed=1.0, *, seconds=None):
    """Play a RAW file through the live camera session at ``speed``; ``value`` is ``None``."""
    if speed <= 0:
        raise AgentError("bad_argument", "speed must be positive")
    p = _replay_source(path)
    ctx.infer("format", "EVT21", "header", "the file's RAW header names EVT 2.1, the only format the replay backend serves", "raw_header")
    t0 = time.perf_counter()
    cam = _ue.live.replay(p, speed=float(speed))
    n, windows, first, last, stopped = _drive(cam.stream(delta_t=10_000), seconds, t0)
    ledger = cam.stop()
    wall = time.perf_counter() - t0
    ctx.phase("replay", t0)
    if stopped:
        ctx.stops.append(_omission("Capture", "RequestedStop", True, f"stopped after the requested {seconds} s"))
    ctx.ledger = ledger
    span = None if first is None else last - first
    ctx.outputs = {"events": n, "windows": windows, "wall_s": round(wall, 6), "sensor_span_us": span, "speed": speed,
                   "realtime_factor": None if not span else round(span / 1e6 / wall, 4), "frames": cam.frames}
    ctx.explain = (f"Replayed {_plain(n)} events at speed {speed}: {0 if span is None else span / 1e6:.3f} s of sensor time in "
                   f"{wall:.3f} s of wall time" + (f" (real-time factor {round(span / 1e6 / wall, 4)})" if span else "") + ". "
                   + ledger_section(ledger)["why"])
    return None


def _findings(section, backward):
    out = []
    for r in section["damage"]:
        ev = r["events"]
        out.append({"severity": "loss" if ev["lo"] > 0 else "damage", "stage": r["stage"], "cause": r["cause"],
                    "what": _cause_text(r), "events": ev, "bytes": r["bytes"], "first_offset": r["first_offset"],
                    "recovery": "kept every event before the damage"
                    if (r["stage"], r["cause"]) == ("Io", "TruncatedStream") and r["first_offset"] is not None
                    else RECOVERY.get(r["cause"], "counted in the ledger; the other events were delivered")})
    for r in section["records"]:
        if (r["stage"], r["cause"]) == ("Io", "Unknown") and not r["declared"]:
            out.append({"severity": "unproven", "stage": r["stage"], "cause": r["cause"], "what": CAUSE_TEXT["Unknown"],
                        "events": r["events"], "bytes": r["bytes"], "first_offset": r["first_offset"], "recovery": RECOVERY["Unknown"]})
    for a in section["anomalies"]:
        out.append({"severity": "note", "stage": a["stage"], "cause": "anomaly", "what": f"{a['name']} ({a['count']})",
                    "events": None, "bytes": None, "first_offset": None, "recovery": "reported only"})
    if backward:
        out.append({"severity": "note", "stage": "Decode", "cause": "backward_steps", "what": f"{backward} timestamps step backwards",
                    "events": None, "bytes": None, "first_offset": None, "recovery": "events kept in file order"})
    return out


@_tool("diagnose")
def diagnose(ctx, path, *, format=None, chip=None, stream=None, geometry=None):
    """The damage a file holds and what each recovery mode keeps; an unopenable file is a finding, not an error."""
    p = _file(path)
    given = _open_kwargs(format, chip, stream, geometry)
    try:
        rec, opts = _open(ctx, p, given)
        t0 = time.perf_counter()
        s = _scan(rec)
        ctx.phase("scan", t0)
    except AgentError as e:
        if e.type not in ("damaged", "unknown_format"):
            raise
        ctx.ledger = None
        ctx.outputs = {"readable": False, "format": None, "events": 0, "findings": [{"severity": "fatal", "stage": "Io", "cause": e.type,
                       "what": e.message, "events": None, "bytes": None, "first_offset": None, "recovery": "none: the file cannot be opened"}],
                       "modes": {}, "applied": None}
        ctx.explain = f"Unreadable: {e.message}"
        return ctx.outputs
    except _ue.ReadError as e:
        ctx.ledger = None
        ctx.outputs = {"readable": False, "format": None, "events": 0, "findings": [{"severity": "fatal", "stage": "Io", "cause": "damaged",
                       "what": f"{e}", "events": None, "bytes": None, "first_offset": None, "recovery": "none: the read stopped"}],
                       "modes": {}, "applied": None}
        ctx.explain = f"Unreadable: {e}"
        return ctx.outputs
    ctx.ledger = s["ledger"]
    section = ledger_section(s["ledger"])
    findings = _findings(section, s["backward"])
    modes, applied = {}, None
    if rec.format == "MCAP":
        applied = "point_in_time"
        for mode in ("strict", "point_in_time", "salvage"):
            row = {"events": None, "state": None, "holes": None, "error": None}
            try:
                info = _ue.archive.inspect(p, mode)
                row["holes"] = len(info.get("holes", []))
                row["records"] = info.get("records")
                ms = _scan(_ue.open(p, archive_mode=mode))
                row["events"], row["state"] = ms["events"], ledger_section(ms["ledger"])["state"]
                row["events_lost"] = ledger_section(ms["ledger"])["events_lost"]
            except Exception as e:
                row["error"] = f"{e}"
            modes[mode] = row
    ctx.outputs = {"readable": True, "format": rec.format, "events": s["events"], "findings": findings, "modes": modes, "applied": applied,
                   "open_options": opts}
    worst = [f for f in findings if f["severity"] in ("loss", "damage")]
    head = "; ".join(f"{f['what']} ({f['stage']}/{f['cause']}, events {f['events']['lo']}..{f['events']['hi'] if f['events']['hi'] is not None else 'unbounded'}): {f['recovery']}"
                     for f in worst[:4]) or "no damage found"
    mode_text = "" if not modes else " Archive modes: " + "; ".join(
        f"{m} {'error: ' + r['error'][:80] if r['error'] else _plain(r['events']) + ' events, ' + r['state']}" for m, r in modes.items()) + f"; the default read uses {applied}."
    ctx.explain = f"{rec.format}, {_plain(s['events'])} events delivered. {head}. {section['why']}{mode_text}"
    return ctx.outputs


@_tool("ledger")
def ledger(ctx, path, *, format=None, chip=None, stream=None, geometry=None):
    """A file's loss ledger; ``value`` is the :class:`Ledger`."""
    rec, opts = _open(ctx, path, _open_kwargs(format, chip, stream, geometry))
    t0 = time.perf_counter()
    s = _scan(rec)
    ctx.phase("scan", t0)
    ctx.ledger = s["ledger"]
    section = ledger_section(s["ledger"])
    ctx.outputs = {"events": s["events"], "persisted": s["ledger"].to_dict(), "open_options": opts,
                   "input_loss_chain": chain_section(rec.input_loss_chain)}
    ctx.explain = f"{rec.format}: {_plain(s['events'])} events delivered. {section['why']}" + _chain_text(ctx.outputs["input_loss_chain"])
    return s["ledger"]


def _merge_sections(sections, paths):
    recs = [r for s in sections for r in s["records"]]
    decl = [d for s in sections for d in s["declarations"]]
    damage = [r for s in sections for r in s["damage"]]
    lo = sum(s["events_lost"]["lo"] for s in sections)
    his = [s["events_lost"]["hi"] for s in sections]
    lost = _interval(lo, None if None in his else sum(his))
    state = ("lossy" if lo > 0 else "unproven" if any(not r["declared"] for r in recs) or lost["hi"] != 0
             else "clean_except_declared" if decl else "clean")
    why = f"{len(sections)} files read; each file's ledger is in outputs.files[].ledger. " + " ".join(
        f"{Path(p).name}: {s['why']}" for p, s in zip(paths, sections))
    return {"state": state, "events_lost": lost, "declarations": decl, "records": recs, "damage": damage,
            "anomalies": [a for s in sections for a in s["anomalies"]], "why": why}


@_tool("compare")
def compare(ctx, paths):
    """Group files by identical event content."""
    if isinstance(paths, (str, os.PathLike)) or len(paths) < 2:
        raise AgentError("bad_argument", "compare takes a list of two or more paths")
    rows, covs, sections = [], [], []
    for p in paths:
        r = inspect(p).receipt
        if r["status"] == "error":
            raise AgentError(r["error"]["type"], f"{p}: {r['error']['message']}", r["error"]["hint"], r["error"]["next"])
        covs.append(r["coverage"])
        sections.append(r["ledger"])
        o = r["outputs"]
        rows.append({"path": o["path"], "format": o["format"], "events": o["events"], "geometry": o["geometry"],
                     "t_first": o["t_first"], "sha256": o["fingerprint"]["sha256"], "state": r["ledger"]["state"], "status": r["status"],
                     "ledger": {k: r["ledger"][k] for k in ("state", "events_lost", "declarations", "damage", "why")},
                     "inferred": {k: v["value"] for k, v in r["inferred"].items() if k in ("chip", "format", "geometry") and v["source"] in ("inferred", "default")}})
    groups = {}
    for row in rows:
        groups.setdefault((row["sha256"], row["events"]), []).append(row)
    out = []
    for (sha, n), members in groups.items():
        out.append({"files": [m["path"] for m in members], "formats": [m["format"] for m in members], "events": n,
                    "sha256": sha, "same_time_origin": len({m["t_first"] for m in members}) == 1})
    out.sort(key=lambda g: -len(g["files"]))
    ctx.covered = _coverage(sum(c["requested"] for c in covs), None,
                            [dict(o, why=f"{Path(paths[i]).name}: {o['why']}") for i, c in enumerate(covs) for o in c["omissions"]])
    ctx.ledger = _merge_sections(sections, [r["path"] for r in rows])
    ctx.outputs = {"groups": out, "files": rows}
    same = [g for g in out if len(g["files"]) > 1]
    ctx.explain = (f"{len(paths)} files form {len(out)} acquisition group(s) by identical event content (t relative to the first event, "
                   f"x, y, p, in order). " + " ".join(
                       f"Same: {', '.join(Path(f).name for f in g['files'])} ({_plain(g['events'])} events"
                       + ("" if g["same_time_origin"] else ", different time origins") + ")." for g in same)
                   + ("" if same else "No two files hold the same events."))
    return out


def _check(schema, value, where, problems):
    types = schema.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else types
        kinds = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
        ok = False
        for t in types:
            if t == "integer":
                ok |= isinstance(value, int) and not isinstance(value, bool)
            elif t == "number":
                ok |= isinstance(value, (int, float)) and not isinstance(value, bool)
            else:
                ok |= isinstance(value, kinds[t])
        if not ok:
            problems.append(f"{where}: {type(value).__name__} is not {'/'.join(types)}")
            return
    if "const" in schema and value != schema["const"]:
        problems.append(f"{where}: {value!r} is not {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{where}: {value!r} not in {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and "minimum" in schema and value < schema["minimum"]:
        problems.append(f"{where}: {value} < {schema['minimum']}")
    if isinstance(value, str) and len(value) < schema.get("minLength", 0):
        problems.append(f"{where}: empty")
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                problems.append(f"{where}: missing {k}")
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                _check(props[k], v, f"{where}.{k}", problems)
            elif extra is False:
                problems.append(f"{where}: unexpected {k}")
            elif isinstance(extra, dict):
                _check(extra, v, f"{where}.{k}", problems)
    if isinstance(value, list) and not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
        problems.append(f"{where}: {len(value)} items")
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            _check(schema["items"], v, f"{where}[{i}]", problems)


_INTERVAL = {"type": "object", "required": ["lo", "hi", "certainty"], "additionalProperties": False,
             "properties": {"lo": {"type": "integer", "minimum": 0}, "hi": {"type": ["integer", "null"], "minimum": 0},
                            "certainty": {"enum": ["exact", "between", "unknown"]}}}
_RECORD = {"type": "object", "additionalProperties": False,
           "required": ["stage", "cause", "events", "bytes", "words", "frames", "packets", "first_offset", "incident", "declared"],
           "properties": {"stage": {"type": "string"}, "cause": {"type": "string"}, "events": _INTERVAL,
                          "bytes": {"type": "integer", "minimum": 0}, "words": {"type": "integer", "minimum": 0},
                          "frames": {"type": "integer", "minimum": 0}, "packets": {"type": "integer", "minimum": 0},
                          "first_offset": {"type": ["integer", "null"]}, "incident": {"type": "array", "items": {"type": "integer"}},
                          "declared": {"type": "boolean"}}}
LEDGER_SCHEMA = {"type": "object", "additionalProperties": False,
                 "required": ["state", "events_lost", "declarations", "records", "damage", "anomalies", "why"],
                 "properties": {"state": {"enum": list(STATES)}, "events_lost": dict(_INTERVAL, type=["object", "null"]),
                                "declarations": {"type": "array", "items": {"type": "object", "required": ["kind", "incident"],
                                                                            "properties": {"kind": {"enum": sorted(DECLARATION_TEXT)}}}},
                                "records": {"type": "array", "items": _RECORD}, "damage": {"type": "array", "items": _RECORD},
                                "anomalies": {"type": "array", "items": {"type": "object", "required": ["stage", "name", "count"]}},
                                "why": {"type": "string", "minLength": 1}}}
RECEIPT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema", "$id": f"urn:event_vision_sdk:receipt:{VERSION}", "title": "event_vision_sdk tool receipt",
    "type": "object", "additionalProperties": False,
    "required": ["schema", "version", "tool", "ok", "status", "coverage", "inputs", "inferred", "outputs", "ledger", "timings", "explain", "error", "sdk"],
    "properties": {
        "schema": {"const": SCHEMA}, "version": {"const": VERSION}, "tool": {"enum": list(TOOLS)}, "ok": {"type": "boolean"},
        "status": {"enum": list(STATUSES)},
        "coverage": {"type": ["object", "null"], "additionalProperties": False,
                     "required": ["unit", "requested", "delivered", "undecoded", "windows", "events_omitted", "omissions", "complete", "why"],
                     "properties": {"unit": {"const": "bytes"}, "requested": {"type": ["integer", "null"], "minimum": 0},
                                    "delivered": {"type": ["integer", "null"], "minimum": 0}, "undecoded": {"type": "integer", "minimum": 0},
                                    "windows": {"type": ["object", "null"], "required": ["requested", "delivered"],
                                                "properties": {"requested": {"type": "integer", "minimum": 0}, "delivered": {"type": "integer", "minimum": 0}}},
                                    "events_omitted": _INTERVAL,
                                    "omissions": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                  "required": ["stage", "cause", "events", "bytes", "packets", "frames", "windows", "requested", "why"],
                                                  "properties": {"stage": {"type": "string"}, "cause": {"type": "string"}, "events": _INTERVAL,
                                                                 "bytes": {"type": "integer", "minimum": 0}, "packets": {"type": "integer", "minimum": 0},
                                                                 "frames": {"type": "integer", "minimum": 0}, "windows": {"type": ["object", "null"]},
                                                                 "requested": {"type": "boolean"}, "why": {"type": "string", "minLength": 1}}}},
                                    "complete": {"type": "boolean"}, "why": {"type": "string", "minLength": 1}}},
        "inputs": {"type": "object"},
        "inferred": {"type": "object", "additionalProperties": {"type": "object", "required": ["value", "source", "basis", "why", "candidates", "settled"],
                                                                 "additionalProperties": False,
                                                                 "properties": {"value": {}, "source": {"enum": list(SOURCES)}, "basis": {"type": "string", "minLength": 1},
                                                                                "why": {"type": "string", "minLength": 1}, "candidates": {"type": "array"},
                                                                                "settled": {"type": "boolean"}}}},
        "outputs": {"type": "object"}, "ledger": LEDGER_SCHEMA,
        "timings": {"type": "object", "required": ["total_s"], "properties": {"total_s": {"type": "number", "minimum": 0}, "phases": {"type": "object"}}},
        "explain": {"type": "string", "minLength": 1},
        "error": {"type": ["object", "null"], "required": ["type", "message", "hint", "next"], "additionalProperties": False,
                  "properties": {"type": {"enum": list(ERROR_TYPES)}, "message": {"type": "string", "minLength": 1},
                                 "hint": {"type": ["string", "null"]}, "next": {"type": ["object", "null"]}}},
        "sdk": {"type": "object", "required": ["version", "platform"]},
    },
}
OUTPUTS = {"inspect": ["format", "geometry", "time_unit", "t_first", "t_last", "duration", "events", "event_count_bound", "file_bytes"],
           "open_plan": ["task_class", "route", "representation", "consumer", "geometry", "next"],
           "read": ["consumer", "events", "geometry", "columns", "sha256", "consumer_sha256", "input_loss_chain"],
           "convert": ["out", "format", "proof", "output_ledger", "lossless"],
           "represent": ["kind", "params", "shape", "dtype", "events", "windows", "geometry", "sha256"],
           "capture": ["backend", "events", "windows", "wall_s", "sensor_span_us", "recorded"],
           "replay": ["events", "windows", "wall_s", "sensor_span_us", "speed"],
           "diagnose": ["readable", "format", "events", "findings", "modes", "applied"],
           "ledger": ["events", "persisted", "input_loss_chain"],
           "compare": ["groups", "files"]}
_INT0 = {"type": "integer", "minimum": 0}
_CHAIN = {"type": "array", "items": {"type": "object", "required": ["hop", "state", "events_lost", "why"], "additionalProperties": False,
                                     "properties": {"hop": {"type": "integer", "minimum": 1}, "state": {"enum": list(STATES)},
                                                    "events_lost": dict(_INTERVAL, type=["object", "null"]), "why": {"type": "string", "minLength": 1}}}}
_GEOM = {"type": ["array", "null"], "items": {"type": "integer", "minimum": 1}, "minItems": 2, "maxItems": 2}
_SHA = {"type": "string", "minLength": 64}
_FINDING = {"type": "object", "required": ["severity", "stage", "cause", "what", "events", "recovery"],
            "properties": {"severity": {"enum": ["fatal", "loss", "damage", "unproven", "note"]}, "events": dict(_INTERVAL, type=["object", "null"]),
                           "what": {"type": "string", "minLength": 1}, "recovery": {"type": "string", "minLength": 1}}}
OUTPUT_SCHEMAS = {
    "inspect": {"format": {"type": "string"}, "geometry": _GEOM, "occupied_extent": _GEOM, "time_unit": {"enum": ["us", "ns"]},
                "t_first": {"type": ["integer", "null"]}, "t_last": {"type": ["integer", "null"]}, "duration": {"type": ["integer", "null"], "minimum": 0},
                "events": _INT0, "event_count_bound": _INTERVAL, "file_bytes": _INT0, "backward_steps": _INT0, "input_loss_chain": _CHAIN},
    "open_plan": {"request": {"type": "object", "required": ["operation", "target", "parameters"], "properties": {"operation": {"type": "string"}, "parameters": {"type": "object"}}},
                  "task_class": {"type": "string"}, "route": {"type": "object", "required": ["reader", "why"], "properties": {"reader": {"enum": ["whole", "stream"]}}},
                  "representation": {"type": ["object", "null"]}, "consumer": {"enum": list(CONSUMERS)}, "geometry": _GEOM,
                  "next": {"type": ["object", "null"], "required": ["tool", "arguments"], "properties": {"tool": {"enum": list(TOOLS)}, "arguments": {"type": "object"}}},
                  "loss_verdicts": {"type": "array", "items": {"type": "object", "required": ["verdict"], "properties": {
                      "verdict": {"enum": ["irrelevant", "bounded", "estimated", "invalidates", "unknown"]}, "events": _INTERVAL}}},
                  "acquisition_completeness": {"enum": ["complete", "declared_boundary", "unproven", "incomplete"]},
                  "decode_fidelity": {"enum": ["exact", "lossy", "unknown"]}},
    "read": {"consumer": {"enum": list(CONSUMERS)}, "events": _INT0, "geometry": _GEOM, "columns": {"type": "object"}, "sha256": _SHA, "consumer_sha256": _SHA,
             "input_loss_chain": _CHAIN},
    "convert": {"out": {"type": "string", "minLength": 1}, "format": {"type": "string"}, "bytes": _INT0,
                "proof": {"type": "object", "required": ["events_in", "events_out", "sha256_in", "sha256_out", "equal"],
                          "properties": {"events_in": _INT0, "events_out": _INT0, "sha256_in": _SHA, "sha256_out": _SHA, "equal": {"type": "boolean"}}},
                "output_ledger": LEDGER_SCHEMA, "lossless": {"type": "boolean"}, "input_loss_chain": _CHAIN, "output_loss_chain": _CHAIN, "declarations": {"type": "array", "items": {"type": "object", "required": ["kind", "why"]}},
                "input_ledger_carried": {"type": ["object", "null"], "required": ["key", "round_trip"], "properties": {"round_trip": {"const": True}}}},
    "represent": {"kind": {"enum": sorted(set(KINDS.values()))}, "params": {"type": "object"}, "shape": {"type": "array", "items": _INT0},
                  "dtype": {"type": "string"}, "events": _INT0, "geometry": _GEOM, "sha256": _SHA,
                  "windows": {"type": "object", "required": ["window_us", "seen", "kept"], "properties": {"seen": _INT0, "kept": _INT0}}},
    "capture": {"backend": {"type": "string"}, "events": _INT0, "windows": _INT0, "wall_s": {"type": "number", "minimum": 0},
                "sensor_span_us": {"type": ["integer", "null"], "minimum": 0}, "recorded": {"type": ["object", "null"]}},
    "replay": {"events": _INT0, "windows": _INT0, "wall_s": {"type": "number", "minimum": 0}, "sensor_span_us": {"type": ["integer", "null"], "minimum": 0},
               "speed": {"type": "number", "minimum": 0}},
    "diagnose": {"readable": {"type": "boolean"}, "format": {"type": ["string", "null"]}, "events": _INT0, "findings": {"type": "array", "items": _FINDING},
                 "modes": {"type": "object"}, "applied": {"type": ["string", "null"]}},
    "ledger": {"events": _INT0, "persisted": {"type": "object", "required": ["schema"]}, "input_loss_chain": _CHAIN},
    "compare": {"groups": {"type": "array", "items": {"type": "object", "required": ["files", "events", "sha256"]}},
                "files": {"type": "array", "items": {"type": "object", "required": ["path", "format", "events", "ledger"],
                                                     "properties": {"events": _INT0, "ledger": {"type": "object", "required": ["state", "events_lost"]}}}}},
}
OUTPUT_SCHEMAS = {k: {"type": "object", "required": OUTPUTS[k], "properties": v} for k, v in OUTPUT_SCHEMAS.items()}


def _intervals(value, where, problems):
    if isinstance(value, dict):
        if set(value) == {"lo", "hi", "certainty"} and isinstance(value["lo"], int):
            lo, hi, c = value["lo"], value["hi"], value["certainty"]
            want = "unknown" if hi is None else "exact" if hi == lo else "between"
            if hi is not None and hi < lo:
                problems.append(f"{where}: upper bound {hi} below lower bound {lo}")
            elif c != want:
                problems.append(f"{where}: certainty {c} does not match lo {lo}, hi {hi}")
        for k, v in value.items():
            _intervals(v, f"{where}.{k}", problems)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _intervals(v, f"{where}[{i}]", problems)


def validate(receipt):
    """Check a receipt against the receipt schema; returns a list of problems, empty when it is valid."""
    problems = []
    _check(RECEIPT_SCHEMA, receipt, "receipt", problems)
    if problems:
        return problems
    status, cov = receipt["status"], receipt["coverage"]
    if receipt["ok"] != (status == "ok"):
        problems.append("receipt: ok must be true exactly when status is ok")
    if (status == "error") != (receipt["error"] is not None):
        problems.append("receipt: error must be set exactly when status is error")
    if status == "partial" and (cov is None or cov["complete"]):
        problems.append("receipt: a partial receipt must carry incomplete coverage")
    if status == "ok" and cov is not None and not cov["complete"]:
        problems.append("receipt: ok with incomplete coverage hides a partial delivery")
    if receipt["tool"] in DELIVERING and status != "error" and cov is None:
        problems.append(f"receipt: {receipt['tool']} delivers events and must report coverage")
    if cov is not None:
        if cov["requested"] is not None and (cov["delivered"] is None or cov["delivered"] + cov["undecoded"] != cov["requested"]):
            problems.append("coverage: delivered plus undecoded must equal requested")
        w = cov["windows"]
        missing = [o for o in cov["omissions"] if not o["requested"]]
        if cov["complete"] != (not missing) or cov["undecoded"] != sum(o["bytes"] for o in missing):
            problems.append("coverage: complete must mean no omission the caller did not ask for")
        if w is not None and w["delivered"] != w["requested"] and not any(o["windows"] for o in missing):
            problems.append("coverage: dropped windows must be listed as an omission")
        if receipt["tool"] != "compare":
            listed = {(o["stage"], o["cause"]) for o in missing}
            hidden = [o for o in omissions(receipt["ledger"]) if not o["requested"] and (o["stage"], o["cause"]) not in listed]
            if hidden:
                problems.append("coverage: the ledger records omissions the coverage does not list: "
                                + ", ".join(f"{o['stage']}/{o['cause']}" for o in hidden))
    if status != "error":
        _check(OUTPUT_SCHEMAS[receipt["tool"]], receipt["outputs"], "receipt.outputs", problems)
    _intervals(receipt, "receipt", problems)
    for k, v in receipt["timings"].get("phases", {}).items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
            problems.append(f"receipt.timings.phases.{k}: {v!r} is not a nonnegative number of seconds")
    err = receipt["error"] or {}
    if err.get("type") == "ambiguous":
        nxt = err.get("next") or {}
        if not (nxt.get("options") or nxt.get("candidates")):
            problems.append("receipt.error: an ambiguous answer must list its candidates")
    led = receipt["ledger"]
    state, lost = led["state"], led["events_lost"]
    if state == "none":
        if lost is not None or led["records"] or led["declarations"]:
            problems.append("ledger: state none carries records")
    elif lost is None:
        problems.append("ledger: events_lost missing")
    else:
        rules = {"clean": lost["lo"] == 0 and lost["hi"] == 0 and not led["damage"] and not led["records"],
                 "clean_except_declared": lost["lo"] == 0 and lost["hi"] == 0 and bool(led["declarations"]) and not led["damage"],
                 "unproven": lost["lo"] == 0 and lost["hi"] != 0,
                 "lossy": lost["lo"] > 0}
        if not rules[state]:
            problems.append(f"ledger: state {state} contradicts events_lost {lost}, {len(led['declarations'])} declarations, {len(led['damage'])} damage records")
    declared = {tuple(d["incident"]) for d in led["declarations"]}
    for r in led["records"]:
        if r["declared"] != (tuple(r["incident"]) in declared):
            problems.append(f"ledger: record {r['stage']}/{r['cause']} declared={r['declared']} disagrees with the declarations")
    for d in declared:
        if not any(tuple(r["incident"]) == d for r in led["records"]):
            problems.append(f"ledger: declaration for incident {list(d)} has no record")
    want = [r for r in led["records"] if not r["declared"] and (r["stage"], r["cause"]) != ("Io", "Unknown")]
    if led["damage"] != want:
        problems.append("ledger: damage must list every undeclared record other than Io/Unknown")
    for k, v in receipt["inferred"].items():
        if v["source"] == "inferred" and not v["candidates"]:
            problems.append(f"inferred.{k}: an inferred value must keep its candidate list")
        if not v["settled"] and v["value"] is not None:
            problems.append(f"inferred.{k}: a value the file cannot settle must not be given as one value")
    if status != "error" and receipt["tool"] == "inspect" and lost is not None:
        o = receipt["outputs"]
        g = o["geometry"]
        unsettled = g is None and not receipt["inferred"].get("geometry", {}).get("settled", True)
        if not unsettled and not (isinstance(g, list) and len(g) == 2 and all(isinstance(v, int) and v > 0 for v in g)):
            problems.append(f"outputs.geometry: {g} is not two positive integers")
        bound = o["event_count_bound"]
        if bound["lo"] != o["events"] + lost["lo"] or (bound["hi"] != (None if lost["hi"] is None else o["events"] + lost["hi"])):
            problems.append("outputs.event_count_bound must be events plus the ledger's events_lost")
    return problems


TOOL_FUNCTIONS = {"inspect": inspect, "open_plan": open_plan, "read": read, "convert": convert, "represent": represent,
                  "capture": capture, "replay": replay, "diagnose": diagnose, "ledger": ledger, "compare": compare}

__all__ = ["AgentError", "CONSUMERS", "ERROR_TYPES", "LEDGER_SCHEMA", "OUTPUTS", "RECEIPT_SCHEMA", "Result", "SCHEMA", "STATES",
           "TOOLS", "TOOL_FUNCTIONS", "VERSION", "capture", "chain_section", "compare", "convert", "diagnose", "inspect", "ledger", "ledger_section",
           "open_plan", "read", "replay", "represent", "validate"]
