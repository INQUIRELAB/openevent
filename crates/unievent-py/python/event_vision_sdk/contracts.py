import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np

ESTABLISHED = "established"
CANDIDATE = "candidate"
VIOLATED = "violated"
UNCHECKED = "unchecked"
FIELDS = ("geometry", "axes", "polarity", "time_unit", "time_origin", "count", "ordering")
SCHEMA = "event_vision_sdk.contracts/1"
OK_MEANS = "no detected violation; the fields listed in unchecked were not compared with the file"

SENSORS = {
    "GenX320": (320, 320, "Prophesee GenX320 datasheet"),
    "IMX636": (1280, 720, "Sony/Prophesee IMX636 datasheet"),
    "Gen4.1": (1280, 720, "Prophesee Gen4.1 HD"),
    "Gen3.1 VGA": (640, 480, "Prophesee Gen3.1 VGA"),
    "Gen3 ATIS": (480, 360, "Prophesee Gen3 ATIS"),
    "DVS128": (128, 128, "iniVation DVS128"),
    "DAVIS240": (240, 180, "iniVation DAVIS240"),
    "DAVIS346": (346, 260, "iniVation DAVIS346"),
    "DVXplorer": (640, 480, "iniVation DVXplorer"),
    "DVXplorer Lite": (320, 240, "iniVation DVXplorer Lite"),
}
HEADER_SENSOR = {
    ("sensor_name", "GenX320"): "GenX320",
    ("sensor_name", "IMX636"): "IMX636",
    ("plugin_name", "hal_plugin_gen41_evk3"): "Gen4.1",
    ("plugin_name", "hal_plugin_imx636_evk4"): "IMX636",
    ("plugin_name", "hal_plugin_gen31_fx3"): "Gen3.1 VGA",
    ("plugin_name", "hal_plugin_gen3_fx3"): "Gen3.1 VGA",
    ("plugin_name", "hal_plugin_gen31_evk2"): "Gen3.1 VGA",
}
FORMAT_SENSORS = {
    "evt2": ("Gen3.1 VGA", "Gen3 ATIS", "Gen4.1", "IMX636", "GenX320"),
    "evt21": ("GenX320", "IMX636", "Gen4.1"),
    "evt3": ("Gen4.1", "IMX636", "GenX320"),
    "dat": ("Gen3.1 VGA", "Gen3 ATIS", "Gen4.1", "IMX636", "GenX320"),
    "aedat2": ("DVS128", "DAVIS240", "DAVIS346"),
    "aedat4": ("DAVIS346", "DVXplorer", "DVXplorer Lite", "DAVIS240"),
}
DATASETS = {"nmnist": (34, 34, "N-MNIST: ATIS saccades cropped to 34x34 (Orchard et al. 2015)")}
CHIPS = ("dvs128", "davis")
EVT3_PREFIX_WORDS = 1 << 22


class ContractViolation(ValueError):
    """An operation refused because a contract field is violated; carries ``report``, ``operation`` and ``violations``."""
    def __init__(self, report, operation="read", fields=None):
        self.report = report
        self.operation = operation
        self.violations = [v for v in report.violations() if fields is None or v.field in fields]
        first = self.violations[0]
        super().__init__(f"{operation} refused: {first.field} violated: {first.reason}; witness {json.dumps(first.witness, default=str)}")


@dataclass
class Verdict:
    """One field's verdict: ``kind`` is established, candidate, violated or unchecked, with ``value``, ``source`` and ``witness``."""
    field: str
    kind: str
    value: object = None
    candidates: list = None
    source: str = None
    reason: str = None
    witness: dict = None
    scope: dict = None

    def as_dict(self):
        """The verdict as a dict without its empty fields."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class Report:
    """The verdicts for each field of a file's events; ``ok`` when none is violated."""
    path: str
    format: str
    fields: dict
    evidence: dict
    schema: str = SCHEMA
    bound: object = field(default=None, repr=False, compare=False)
    subject: str = "events"

    def violations(self):
        """The violated verdicts."""
        return [v for v in self.fields.values() if v.kind == VIOLATED]

    def unsettled(self):
        """The candidate verdicts."""
        return [v for v in self.fields.values() if v.kind == CANDIDATE]

    def unchecked(self):
        """The names of the fields that were not compared."""
        return [v.field for v in self.fields.values() if v.kind == UNCHECKED]

    @property
    def ok(self):
        """True when no field is violated; the fields listed in ``unchecked`` were not compared."""
        return not self.violations()

    def as_dict(self):
        """The report as a JSON-ready dict."""
        return dict(schema=self.schema, path=self.path, format=self.format, ok=self.ok, ok_means=OK_MEANS, unchecked=self.unchecked(),
                    fields={k: v.as_dict() for k, v in self.fields.items()}, evidence=self.evidence)

    def raise_if_violated(self, operation="read"):
        """Raise :class:`ContractViolation` for ``operation`` when a field is violated; otherwise return the report."""
        if not self.ok:
            raise ContractViolation(self, operation)
        return self


@dataclass
class Evidence:
    """What a file says about itself: format, geometry, chip and count, and the source of each."""
    path: str
    format: str = None
    format_source: str = None
    header: list = field(default_factory=list)
    data_offset: int = 0
    geometry: tuple = None
    geometry_source: str = None
    geometry_line: str = None
    chip: str = None
    chip_source: str = None
    convention: str = None
    convention_source: str = None
    count: int = None
    count_candidates: dict = None
    count_source: str = None
    stored: dict = None
    stored_scope: str = None
    record_offsets: object = None
    record_size: int = None
    origins: dict = None
    unit_source: str = None
    polarity_source: str = None
    axes_source: str = None
    unchecked: dict = field(default_factory=dict)
    source: dict = None

    def summary(self):
        """The evidence as a dict without its empty fields."""
        s = dict(source=self.source, format=self.format, format_source=self.format_source, geometry=self.geometry, geometry_source=self.geometry_source,
                 chip=self.chip, chip_source=self.chip_source, convention=self.convention, convention_source=self.convention_source, count=self.count, count_candidates=self.count_candidates,
                 count_source=self.count_source, stored_scope=self.stored_scope, origins=self.origins, unchecked=self.unchecked)
        return {k: v for k, v in s.items() if v not in (None, {}, [])}


def _sniff(head):
    if head.startswith(b"#!AER-DAT2"):
        return "aedat2"
    if head.startswith(b"#!AER-DAT4"):
        return "aedat4"
    if head.startswith(b"\x89HDF\r\n\x1a\n"):
        return "hdf5"
    if head.startswith(b"\x89MCAP"):
        return "archive"
    if head.startswith(b"%"):
        text = head.decode("latin-1").lower()
        if re.search(r"^% *(evt *2\.1|format +evt21)", text, re.M):
            return "evt21"
        if re.search(r"^% *(evt *3\.0|format +evt3)", text, re.M):
            return "evt3"
        if re.search(r"^% *(evt *2\.0|format +evt2\b)", text, re.M):
            return "evt2"
        if re.search(r"^% *(height|width|version) ", text, re.M):
            return "dat"
    return None


def _percent_header(data):
    lines, pos = [], 0
    while pos < len(data) and data[pos:pos + 1] == b"%":
        end = data.find(b"\n", pos)
        end = len(data) if end < 0 else end + 1
        line = data[pos:end].decode("latin-1").rstrip("\r\n")
        lines.append(line)
        pos = end
        if line.strip() == "% end":
            break
    return lines, pos


def _header_fields(lines):
    out = {}
    for line in lines:
        body = line.lstrip("%").strip()
        if " " in body:
            k, v = body.split(" ", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _sensor_from_header(fields_):
    for (k, v), sensor in HEADER_SENSOR.items():
        if fields_.get(k) == v:
            return sensor, f"{k}={v}"
    return None, None


def _raw_geometry(ev, lines):
    for line in lines:
        m = re.search(r"height=(\d+);width=(\d+)", line) or re.search(r"width=(\d+);height=(\d+)", line)
        if m:
            h, w = (int(m.group(1)), int(m.group(2))) if "height=" in m.group(0)[:8] else (int(m.group(2)), int(m.group(1)))
            ev.geometry, ev.geometry_source, ev.geometry_line = (w, h), "file header (format line)", line
            return
        m = re.match(r"%\s*geometry\s+(\d+)x(\d+)", line, re.I)
        if m:
            ev.geometry, ev.geometry_source, ev.geometry_line = (int(m.group(1)), int(m.group(2))), "file header (geometry line)", line
            return
    hf = _header_fields(lines)
    if "width" in hf and "height" in hf:
        ev.geometry = (int(hf["width"]), int(hf["height"]))
        ev.geometry_source, ev.geometry_line = "file header (Width/Height lines)", f"% Width {hf['width']} / % Height {hf['height']}"
        return
    sensor, key = _sensor_from_header(hf)
    if sensor:
        w, h, src = SENSORS[sensor]
        ev.geometry, ev.geometry_source, ev.geometry_line = (w, h), f"sensor table: header {key} -> {sensor} ({src})", key


def _ffill_index(mask):
    idx = np.where(mask, np.arange(len(mask)), -1)
    np.maximum.accumulate(idx, out=idx)
    return idx


def _unwrap(th, period):
    if len(th) == 0:
        return th
    back = np.zeros(len(th), np.int64)
    back[1:] = np.diff(th) < -(period // 2)
    return th + np.cumsum(back) * period


def _decode_evt2(data):
    w = np.frombuffer(data, "<u4", count=len(data) // 4)
    ty = w >> 28
    is_th = ty == 8
    th_vals = _unwrap((w[is_th] & 0x0FFFFFFF).astype(np.int64) << 6, 1 << 34)
    th_of = np.full(len(w), -1, np.int64)
    th_pos = np.flatnonzero(is_th)
    last = _ffill_index(is_th)
    rank = np.searchsorted(th_pos, last)
    ok = last >= 0
    th_of[ok] = th_vals[rank[ok]]
    cd = ty <= 1
    before = int(np.count_nonzero(cd & ~ok))
    sel = cd & ok
    ws = w[sel]
    t = th_of[sel] + ((ws >> 22) & 0x3F).astype(np.int64)
    first_th = int(th_vals[0]) if len(th_vals) else None
    return dict(t=t, x=((ws >> 11) & 0x7FF).astype(np.int64), y=(ws & 0x7FF).astype(np.int64), p=(ty[sel]).astype(np.int64)), first_th, before


def _evt21_legacy(lines):
    hf = _header_fields(lines)
    return "endianness=legacy" in hf.get("format", "").replace(" ", "") or hf.get("endianness") == "legacy"


def _decode_evt21(data, legacy=False):
    w = np.frombuffer(data, "<u8", count=len(data) // 8)
    if legacy:
        w = (w << np.uint64(32)) | (w >> np.uint64(32))
    ty = w >> np.uint64(60)
    is_th = ty == 8
    th_vals = _unwrap(((w[is_th] >> np.uint64(32)) & np.uint64(0x0FFFFFFF)).astype(np.int64) << 6, 1 << 34)
    last = _ffill_index(is_th)
    ok = last >= 0
    th_pos = np.flatnonzero(is_th)
    cd = (ty <= 1)
    sel = cd & ok
    before = int(np.count_nonzero(cd & ~ok))
    ws = w[sel]
    th = th_vals[np.searchsorted(th_pos, last[sel])]
    ts = th + ((ws >> np.uint64(54)) & np.uint64(0x3F)).astype(np.int64)
    x0 = ((ws >> np.uint64(43)) & np.uint64(0x7FF)).astype(np.int64)
    y0 = ((ws >> np.uint64(32)) & np.uint64(0x7FF)).astype(np.int64)
    p0 = ty[sel].astype(np.int64)
    mask = (ws & np.uint64(0xFFFFFFFF)).astype("<u4")
    bits = np.unpackbits(mask.view(np.uint8).reshape(-1, 4), axis=1, bitorder="little")
    rows, cols = np.nonzero(bits)
    first_th = int(th_vals[0]) if len(th_vals) else None
    return dict(t=ts[rows], x=x0[rows] + cols, y=y0[rows], p=p0[rows]), first_th, before


def _popcount(a):
    a = a.astype(np.uint32)
    return int(np.unpackbits(a.view(np.uint8)).sum())


def _decode_evt3(data, prefix_words=None):
    prefix_words = prefix_words or EVT3_PREFIX_WORDS
    w_all = np.frombuffer(data, "<u2", count=len(data) // 2)
    ty_all = w_all >> 12
    total = int(np.count_nonzero(ty_all == 2)) + _popcount(w_all[ty_all == 4] & 0xFFF) + _popcount(w_all[ty_all == 5] & 0xFF)
    first_th_idx = np.flatnonzero(ty_all == 8)
    first_th = int(w_all[first_th_idx[0]] & 0xFFF) << 12 if len(first_th_idx) else None
    w = w_all[:prefix_words].astype(np.int64)
    ty = w >> 12
    n = len(w)
    is_th, is_tl, is_y = ty == 8, ty == 6, ty == 0
    th_seq = _unwrap((w[is_th] & 0xFFF) << 12, 1 << 24)
    th_full = np.zeros(n, np.int64)
    th_full[is_th] = th_seq
    li = _ffill_index(is_th)
    th_at = np.where(li >= 0, th_full[np.maximum(li, 0)], -1)
    th_raw = w[is_th] & 0xFFF
    th_change = np.zeros(n, bool)
    th_change[is_th] = np.diff(th_raw, prepend=0) != 0
    lt = _ffill_index(is_tl | th_change)
    tl_at = np.where((lt >= 0) & is_tl[np.maximum(lt, 0)], w[np.maximum(lt, 0)] & 0xFFF, 0)
    ly = _ffill_index(is_y)
    y_at = np.where(ly >= 0, w[np.maximum(ly, 0)] & 0x7FF, -1)
    t_at = th_at + tl_at
    widths = np.where(ty == 4, 12, np.where(ty == 5, 8, 0))
    cw = np.cumsum(widths)
    is_base = ty == 3
    lb = _ffill_index(is_base)
    base_x = np.where(lb >= 0, w[np.maximum(lb, 0)] & 0x7FF, -1)
    base_p = np.where(lb >= 0, (w[np.maximum(lb, 0)] >> 11) & 1, -1)
    x0 = base_x + (cw - widths) - np.where(lb >= 0, cw[np.maximum(lb, 0)], 0)
    single = (ty == 2) & (th_at >= 0) & (y_at >= 0)
    vect = ((ty == 4) | (ty == 5)) & (th_at >= 0) & (y_at >= 0) & (lb >= 0)
    vmask = np.where(ty == 4, w & 0xFFF, w & 0xFF).astype("<u4")
    bits = np.unpackbits(vmask.view(np.uint8).reshape(-1, 4), axis=1, bitorder="little")
    bits[~vect] = 0
    rows, cols = np.nonzero(bits)
    s_idx = np.flatnonzero(single)
    order_key = np.concatenate([s_idx * 64, rows * 64 + 1 + cols])
    xs = np.concatenate([w[s_idx] & 0x7FF, x0[rows] + cols])
    ps = np.concatenate([(w[s_idx] >> 11) & 1, base_p[rows]])
    ys = np.concatenate([y_at[s_idx], y_at[rows]])
    ts = np.concatenate([t_at[s_idx], t_at[rows]])
    o = np.argsort(order_key, kind="stable")
    stored = dict(t=ts[o], x=xs[o], y=ys[o], p=ps[o])
    last_complete = n if n == len(w_all) else int(np.flatnonzero(ty == 8)[-1]) if np.any(ty == 8) else 0
    keep = np.concatenate([s_idx, rows])[o] < last_complete
    stored = {k: v[keep] for k, v in stored.items()}
    return stored, first_th, total, n < len(w_all)


def _decode_dat(data):
    n = len(data) // 8
    r = np.frombuffer(data, "<u4", count=n * 2).reshape(-1, 2)
    d = r[:, 1]
    return dict(t=r[:, 0].astype(np.int64), x=(d & 0x3FFF).astype(np.int64), y=((d >> 14) & 0x3FFF).astype(np.int64), p=((d >> 28) & 0xF).astype(np.int64))


JAER_SOURCE = "jAER DVS128.java L595-598 and libcaer dvs128.c L694-701: x = 127 - bits 7-1, y = bits 14-8, p = 1 - bit 0"
RAW_SOURCE = "stored bits: x = bits 7-1, y = bits 14-8, p = bit 0 (iniVation AEDAT 1.0 DVS128 table; the convention asked for by the caller)"


def _aedat2_records(data):
    r = np.frombuffer(data, ">i4", count=(len(data) // 8) * 2).reshape(-1, 2)
    a = r[:, 0].astype(np.int64) & 0xFFFFFFFF
    t = _unwrap(r[:, 1].astype(np.int64), 1 << 32)
    return a, t


def _aedat2_layout(a, t, chip, convention="jaer"):
    if chip == "dvs128":
        keep = (a & ~0x7FFF) == 0
        x, y, p = (a[keep] >> 1) & 127, (a[keep] >> 8) & 127, a[keep] & 1
        if convention == "jaer":
            x, p = 127 - x, 1 - p
        return dict(t=t[keep], x=x, y=y, p=p), np.flatnonzero(keep)
    keep = (a & 0x80000400) == 0
    return dict(t=t[keep], x=(a[keep] >> 12) & 1023, y=(a[keep] >> 22) & 511, p=(a[keep] >> 11) & 1), np.flatnonzero(keep)


def _chip_for_geometry(geometry):
    if geometry is None:
        return None
    hits = [n for n, (w, h, _) in SENSORS.items() if (w, h) == tuple(geometry) and n in ("DVS128", "DAVIS240", "DAVIS346")]
    return {"DVS128": "dvs128", "DAVIS240": "davis", "DAVIS346": "davis"}.get(hits[0]) if len(hits) == 1 else None


def evidence(path, *, format=None, chip=None, geometry=None, convention=None):
    """Collect a file's :class:`Evidence`; ``format``, ``chip``, ``geometry`` and ``convention`` override what the file says."""
    with open(path, "rb") as f:
        data = f.read()
    ev = Evidence(path=os.fspath(path), source=_identity(data))
    sniffed = _sniff(data[:max(4096, _percent_header(data)[1])])
    ev.format, ev.format_source = (format, "caller") if format else (sniffed, "file magic/header")
    if ev.format is None:
        ev.unchecked["format"] = "no header or magic; pass format="
        return ev
    fmt = ev.format
    ev.unit_source = "format specification: timestamps in microseconds"
    if fmt in ("evt2", "evt21", "evt3", "dat"):
        lines, off = _percent_header(data)
        ev.header, ev.data_offset = lines, off
        _raw_geometry(ev, lines)
        body = data[off:]
        if fmt == "dat":
            body = body[2:]
            ev.data_offset += 2
            ev.stored = _decode_dat(body)
            ev.count, ev.count_source = len(ev.stored["t"]), "file size: (size - header - 2) / 8 records"
            ev.record_size = 8
            ev.origins = {"stored": 0, "first_event": int(ev.stored["t"][0]) if ev.count else 0}
            ev.stored_scope = "all records"
        else:
            if fmt == "evt3":
                ev.stored, first_th, total, partial = _decode_evt3(body)
                ev.count, ev.count_source = total, "EVT 3.0 words: ADDR_X + popcount(VECT_12) + popcount(VECT_8)"
                ev.stored_scope = f"first {len(ev.stored['t'])} events (prefix of {EVT3_PREFIX_WORDS} words)" if partial else "all events"
            else:
                if fmt == "evt2":
                    ev.stored, first_th, before = _decode_evt2(body)
                    src = "EVT 2.0 CD words after the first TIME_HIGH"
                else:
                    legacy = _evt21_legacy(lines)
                    ev.stored, first_th, before = _decode_evt21(body, legacy)
                    src = "EVT 2.1 popcount of CD valid masks after the first TIME_HIGH; word order " + ("legacy (header endianness=legacy)" if legacy else "native")
                n = len(ev.stored["t"])
                ev.count, ev.count_source = n, src
                if before:
                    ev.count_candidates = {"after_first_time_high": n, "all_cd": n + before}
                ev.stored_scope = "all events"
            ev.origins = {"absolute": 0}
            if first_th is not None:
                ev.origins["first_time_high"] = first_th
                if fmt == "evt3":
                    ev.origins["first_time_high_less_one_unit"] = first_th - (1 << 12)
            if len(ev.stored["t"]):
                ev.origins["first_event"] = int(ev.stored["t"][0])
        ev.axes_source = ev.polarity_source = f"{fmt} stored-bit layout (format specification)"
    elif fmt == "aedat2":
        end = 0
        lines = []
        while data[end:end + 1] == b"#":
            nl = data.find(b"\n", end)
            lines.append(data[end:nl].decode("latin-1").rstrip("\r"))
            end = nl + 1
        ev.header, ev.data_offset = lines, end
        a, t = _aedat2_records(data[end:])
        text = "\n".join(lines)
        if re.search(r"DVS128", text):
            ev.chip, ev.chip_source = "dvs128", "file header names DVS128"
        elif chip:
            ev.chip, ev.chip_source = chip, "caller"
        elif _chip_for_geometry(geometry):
            ev.chip, ev.chip_source = _chip_for_geometry(geometry), f"sensor table: caller geometry {tuple(geometry)} fits one iniVation sensor"
        if convention not in (None, "jaer", "raw"):
            raise ValueError(f"convention must be 'jaer' or 'raw', not {convention!r}")
        conv = convention or "jaer"
        layouts = {c: _aedat2_layout(a, t, c, conv) for c in CHIPS}
        if ev.chip:
            ev.stored, ev.record_offsets = layouts[ev.chip]
            ev.record_offsets = ev.data_offset + 8 * ev.record_offsets
            ev.count = len(ev.stored["t"])
            ev.count_source = f"file size: {len(a)} records of 8 bytes; {ev.count} are {ev.chip} polarity events"
            ev.stored_scope = "all records"
            if ev.chip == "dvs128":
                ev.convention, ev.convention_source = conv, "caller" if convention else "default"
                ev.axes_source = ev.polarity_source = JAER_SOURCE if conv == "jaer" else RAW_SOURCE
            else:
                ev.axes_source = ev.polarity_source = "DAVIS address layout"
            ev.geometry = (128, 128) if ev.chip == "dvs128" else None
            ev.geometry_source = f"sensor table: chip {ev.chip} ({ev.chip_source})" if ev.geometry else None
        else:
            ev.count_candidates = {c: len(layouts[c][0]["t"]) for c in CHIPS}
            ev.count_source = f"file size: {len(a)} records; polarity events per candidate chip layout"
        ev.record_size = 8
        ev.origins = {"stored": 0, "first_event": int(t[0]) if len(t) else 0}
    elif fmt == "nmnist":
        r = np.frombuffer(data, np.uint8, count=(len(data) // 5) * 5).reshape(-1, 5).astype(np.int64)
        over = r[:, 1] == 240
        t = (((r[:, 2] & 0x7F) << 16) | (r[:, 3] << 8) | r[:, 4]) + (np.cumsum(over) << 13)
        keep = ~over
        r = r[keep]
        ev.stored = dict(t=t[keep], x=r[:, 0], y=r[:, 1], p=r[:, 2] >> 7)
        ev.record_offsets = 5 * np.flatnonzero(keep)
        ev.count, ev.stored_scope, ev.record_size = len(r), "all records", 5
        ev.count_source = f"file size / 5-byte records, less {int(over.sum())} overflow records (y = 240, each adds 2^13 us to later times)"
        w, h, src = DATASETS["nmnist"]
        ev.geometry, ev.geometry_source = (w, h), f"dataset table: {src}"
        ev.origins = {"stored": 0, "first_event": int(ev.stored["t"][0]) if len(r) else 0}
        ev.axes_source = ev.polarity_source = "N-MNIST 40-bit record: x byte 0, y byte 1, p bit 23, t bits 22-0"
    elif fmt == "aedat4":
        m = re.search(rb'key="sizeX" type="int">(\d+)<.*?key="sizeY" type="int">(\d+)<', data[:65536], re.S)
        if m:
            ev.geometry, ev.geometry_source = (int(m.group(1)), int(m.group(2))), "file header (AEDAT4 IOHeader info sizeX/sizeY)"
        for k in ("axes", "polarity", "time_unit", "time_origin", "count", "ordering"):
            ev.unchecked[k] = "AEDAT4 event packets are compressed; the checker carries no independent decompressor"
    elif fmt == "hdf5":
        try:
            import h5py
        except ImportError:
            for k in FIELDS:
                ev.unchecked[k] = "h5py not installed; the checker reads no HDF5 metadata without it"
            return ev
        with h5py.File(path, "r") as f:
            g = f.attrs.get("geometry")
            if g is not None:
                g = g.decode() if isinstance(g, bytes) else str(g)
                w, h = g.split("x")
                ev.geometry, ev.geometry_source, ev.geometry_line = (int(w), int(h)), "file header (HDF5 root attribute geometry)", f"geometry={g}"
            if "CD/events" in f:
                ev.count, ev.count_source = int(f["CD/events"].shape[0]), "HDF5 dataset CD/events shape"
        for k in ("axes", "polarity", "time_unit", "time_origin", "ordering"):
            ev.unchecked[k] = "ECF-compressed events; the checker carries no independent ECF decoder"
    elif fmt == "archive":
        m = re.search(rb'\{"boundary":"[^"]*","format":"([A-Z0-9]+)","preservation":"[^"]*","sensor":"([A-Za-z0-9 .]+)"\}', data[:1 << 20])
        if m and m.group(2).decode() in SENSORS:
            sensor = m.group(2).decode()
            w, h, src = SENSORS[sensor]
            ev.geometry, ev.geometry_source, ev.geometry_line = (w, h), f"sensor table: archive source declaration sensor={sensor} ({src})", m.group(0).decode()
        for k in ("axes", "polarity", "time_unit", "time_origin", "count", "ordering"):
            ev.unchecked[k] = "archive payloads are xdc1/zstd frames; the checker carries no independent decoder"
    else:
        ev.unchecked["format"] = f"no evidence reader for {fmt}"
    if ev.geometry is None and ev.stored is not None and len(ev.stored["x"]):
        ev.unchecked.setdefault("geometry_reason", "no header geometry, sensor field or dataset entry")
    return ev


def _geometry_candidates(ev, x, y):
    if ev.stored is not None and len(ev.stored["x"]):
        ext = (int(ev.stored["x"].max()) + 1, int(ev.stored["y"].max()) + 1)
        why = "occupied extent of the stored coordinates"
    elif len(x):
        ext = (int(x.max()) + 1, int(y.max()) + 1)
        why = "occupied extent of the decoded coordinates"
    else:
        return []
    by_size = {ext: [f"{why} (a crop, an ROI or the whole sensor)"]}
    for name in FORMAT_SENSORS.get(ev.format, tuple(SENSORS)):
        w, h, src = SENSORS[name]
        if w >= ext[0] and h >= ext[1]:
            by_size.setdefault((w, h), []).append(f"sensor table: {name} ({src})")
    return [dict(geometry=list(g), why="; ".join(whys)) for g, whys in by_size.items()]


def _first_diff(a, b):
    n = min(len(a), len(b))
    d = np.flatnonzero(a[:n] != b[:n])
    return int(d[0]) if len(d) else (n if len(a) != len(b) else None)


def _stored_event(ev, i):
    s = ev.stored
    e = dict(index=i, t=int(s["t"][i]), x=int(s["x"][i]), y=int(s["y"][i]), p=int(s["p"][i]))
    if ev.record_offsets is not None:
        e["byte_offset"] = int(ev.record_offsets[i])
    elif ev.record_size and ev.stored_scope == "all records":
        e["byte_offset"] = ev.data_offset + ev.record_size * i
    return e


def _check_geometry(ev, x, y, claimed):
    if ev.geometry is None:
        cands = _geometry_candidates(ev, x, y)
        if not cands:
            return Verdict("geometry", UNCHECKED, reason="no geometry evidence and no events")
        if claimed is not None and len(x) and (int(x.max()) >= claimed[0] or int(y.max()) >= claimed[1]):
            i = int(np.flatnonzero((x >= claimed[0]) | (y >= claimed[1]))[0])
            return Verdict("geometry", VIOLATED, value=list(claimed), reason="decoded coordinates fall outside the claimed geometry",
                           witness=dict(event=i, x=int(x[i]), y=int(y[i]), claimed=list(claimed)), source="decoded coordinates")
        return Verdict("geometry", CANDIDATE, candidates=cands, source="statistics only",
                       reason="cannot be settled from this file: a cropped recording and a smaller sensor look the same",
                       value=None if claimed is None else dict(claimed=list(claimed), settled=False))
    w, h = ev.geometry
    if claimed is not None and tuple(int(v) for v in claimed) != (w, h):
        wit = dict(header=ev.geometry_line or ev.geometry_source, established=[w, h], claimed=[int(claimed[0]), int(claimed[1])])
        out = np.flatnonzero((x >= w) | (y >= h)) if len(x) else []
        if len(out):
            i = int(out[0])
            wit.update(first_out_of_range_event=i, x=int(x[i]), y=int(y[i]), out_of_range_events=int(len(out)))
        return Verdict("geometry", VIOLATED, value=[w, h], source=ev.geometry_source,
                       reason="claimed geometry differs from the file's own", witness=wit)
    if len(x):
        out = np.flatnonzero((x < 0) | (y < 0) | (x >= w) | (y >= h))
        if len(out):
            i = int(out[0])
            return Verdict("geometry", VIOLATED, value=[w, h], source=ev.geometry_source, reason="decoded coordinates fall outside the geometry",
                           witness=dict(header=ev.geometry_line or ev.geometry_source, event=i, x=int(x[i]), y=int(y[i]), out_of_range_events=int(len(out))))
    return Verdict("geometry", ESTABLISHED, value=[w, h], source=ev.geometry_source)


def _check_count(ev, n):
    if ev.count is None:
        if ev.count_candidates:
            hit = [k for k, v in ev.count_candidates.items() if v == n]
            if hit:
                return Verdict("count", CANDIDATE, value=n, candidates=[dict(layout=k, count=v) for k, v in ev.count_candidates.items()],
                               source=ev.count_source, reason=f"decoded count matches the {hit[0]} reading; the file does not settle which")
            return Verdict("count", VIOLATED, value=n, candidates=[dict(layout=k, count=v) for k, v in ev.count_candidates.items()],
                           source=ev.count_source, reason="decoded count matches no admissible reading", witness=dict(decoded=n, admissible=ev.count_candidates))
        return Verdict("count", UNCHECKED, value=n, reason=ev.unchecked.get("count", "no count evidence"))
    if n == ev.count:
        return Verdict("count", ESTABLISHED, value=n, source=ev.count_source)
    if ev.count_candidates and n in ev.count_candidates.values():
        return Verdict("count", CANDIDATE, value=n, candidates=[dict(reading=k, count=v) for k, v in ev.count_candidates.items()], source=ev.count_source,
                       reason="events before the first TIME_HIGH: kept by one reading, dropped by another")
    wit = dict(decoded=n, file=ev.count)
    return Verdict("count", VIOLATED, value=ev.count, source=ev.count_source,
                   reason=f"decoded {n} events; the file holds {ev.count}", witness=wit)


def _aligned(ev, t, n_dec):
    if ev.stored is None:
        return 0
    k = len(ev.stored["t"])
    if ev.stored_scope and ev.stored_scope.startswith("first"):
        return min(k, n_dec)
    return k if n_dec == k else 0


def _check_axes(ev, x, y, k, geom):
    if k == 0:
        return Verdict("axes", UNCHECKED, reason=ev.unchecked.get("axes", "decoded rows not aligned with stored records (count differs)"))
    sx, sy = ev.stored["x"][:k], ev.stored["y"][:k]
    dx, dy = x[:k].astype(np.int64), y[:k].astype(np.int64)
    if np.array_equal(dx, sx) and np.array_equal(dy, sy):
        return Verdict("axes", ESTABLISHED, value="stored bits", source=ev.axes_source)
    if np.array_equal(dx, sy) and np.array_equal(dy, sx) and not np.array_equal(sx, sy):
        i = int(np.flatnonzero(sx != sy)[0])
        return Verdict("axes", VIOLATED, value="x/y swapped", source=ev.axes_source,
                       reason="decoded x equals the stored y field and decoded y the stored x field",
                       witness=dict(_stored_event(ev, i), decoded_x=int(dx[i]), decoded_y=int(dy[i])))
    if geom is not None:
        w, h = geom
        fx, fy = np.array_equal(dx, w - 1 - sx), np.array_equal(dy, h - 1 - sy)
        if (fx or fy) and (fx or np.array_equal(dx, sx)) and (fy or np.array_equal(dy, sy)):
            return Verdict("axes", CANDIDATE, value=dict(flip_x=bool(fx), flip_y=bool(fy)), source=ev.axes_source,
                           reason="orientation differs from the stored bits by a flip; both admissible",
                           candidates=[dict(orientation="stored"), dict(orientation="flipped", flip_x=bool(fx), flip_y=bool(fy))])
    i = _first_diff(np.stack([dx, dy], 1).ravel(), np.stack([sx, sy], 1).ravel()) // 2
    return Verdict("axes", VIOLATED, value="mismatch", source=ev.axes_source, reason="decoded coordinates differ from the stored bits",
                   witness=dict(_stored_event(ev, i), decoded_x=int(dx[i]), decoded_y=int(dy[i])))


def _check_polarity(ev, p, k):
    if k == 0:
        return Verdict("polarity", UNCHECKED, reason=ev.unchecked.get("polarity", "decoded rows not aligned with stored records (count differs)"))
    sp, dp = ev.stored["p"][:k], p[:k].astype(np.int64)
    if np.array_equal(dp, sp):
        return Verdict("polarity", ESTABLISHED, value="1 = ON (stored bit)", source=ev.polarity_source)
    if np.array_equal(dp, 2 * sp - 1):
        return Verdict("polarity", CANDIDATE, value="{-1, 1}", source=ev.polarity_source, reason="same meaning, signed encoding; both admissible",
                       candidates=[dict(encoding="{0,1}"), dict(encoding="{-1,1}")])
    i = int(np.flatnonzero(dp != sp)[0])
    return Verdict("polarity", VIOLATED, source=ev.polarity_source, reason="decoded polarity differs from the stored bit",
                   witness=dict(_stored_event(ev, i), decoded_p=int(dp[i])))


def _check_time(ev, t, k):
    if k == 0:
        r = ev.unchecked.get("time_unit", "decoded rows not aligned with stored records (count differs)")
        return (Verdict("time_unit", UNCHECKED, reason=r), Verdict("time_origin", UNCHECKED, reason=ev.unchecked.get("time_origin", r)))
    st, dt = ev.stored["t"][:k], t[:k].astype(np.int64)
    ds, dd = st - st[0], dt - dt[0]
    if np.array_equal(dd, ds):
        unit = Verdict("time_unit", ESTABLISHED, value="us", source=ev.unit_source)
        scale = 1
    elif np.array_equal(dd, ds * 1000):
        unit = Verdict("time_unit", CANDIDATE, value="ns", source=ev.unit_source, reason="decoded time is the stored microseconds x 1000; both admissible",
                       candidates=[dict(unit="us"), dict(unit="ns")])
        scale = 1000
    else:
        i = int(np.flatnonzero(dd != ds)[0])
        bad = Verdict("time_unit", VIOLATED, source=ev.unit_source, reason="decoded time steps differ from the stored time steps",
                      witness=dict(_stored_event(ev, i), decoded_t=int(dt[i]), stored_step=int(ds[i]), decoded_step=int(dd[i])))
        return bad, Verdict("time_origin", UNCHECKED, reason="time unit violated")
    offset = int(st[0] * scale - dt[0])
    origins = ev.origins or {}
    names = [name for name, off in origins.items() if off * scale == offset]
    cands = [dict(origin=name, offset_us=off) for name, off in origins.items()]
    if names:
        return unit, Verdict("time_origin", CANDIDATE, value=dict(origin=names[0], offset_us=offset // scale), candidates=cands, source="file clock fields",
                             reason=f"time origin is {names[0]}; the file does not fix one origin; all listed are admissible")
    return unit, Verdict("time_origin", VIOLATED, value=dict(offset_us=offset / scale), candidates=cands, source="file clock fields",
                         reason="constant offset matches no admissible origin", witness=dict(_stored_event(ev, 0), decoded_t=int(dt[0])))


def _check_ordering(ev, t, k):
    back = int(np.count_nonzero(np.diff(t.astype(np.int64)) < 0)) if len(t) > 1 else 0
    if k == 0:
        return Verdict("ordering", UNCHECKED, value=dict(backward_steps=back), reason=ev.unchecked.get("ordering", "decoded rows not aligned with stored records"))
    sb = int(np.count_nonzero(np.diff(ev.stored["t"][:k]) < 0))
    db = int(np.count_nonzero(np.diff(t[:k].astype(np.int64)) < 0))
    if sb == db:
        return Verdict("ordering", ESTABLISHED, value=dict(backward_steps=db, order="file order"), source="stored timestamps")
    if db == 0:
        return Verdict("ordering", CANDIDATE, value=dict(backward_steps=0, order="sorted"), source="stored timestamps",
                       reason=f"decoded times are sorted; the file holds {sb} backward steps; both admissible")
    return Verdict("ordering", VIOLATED, value=dict(backward_steps=db), source="stored timestamps",
                   reason=f"decoded order has {db} backward steps; the file has {sb}", witness=dict(decoded=db, file=sb))


def _first(mask):
    return int(np.flatnonzero(mask)[0])


def _outside(x, y, limit):
    bad = np.zeros(max(len(x), len(y)), bool)
    for a, hi in ((x, None if limit is None else limit[0]), (y, None if limit is None else limit[1])):
        a64 = a.astype(np.int64)
        m = a64 < 0 if a.dtype.kind != "u" else np.zeros(len(a), bool)
        if hi is not None:
            m |= a >= hi if a.dtype.kind == "u" else a64 >= hi
        bad[:len(a)] |= m
    return bad


def _local(t, x, y, p, limit):
    out = {}
    lens = dict(t=len(t), x=len(x), y=len(y), p=len(p))
    if len(set(lens.values())) > 1:
        out["count"] = Verdict("count", VIOLATED, source="decoded array", reason="decoded columns have unequal lengths", witness=lens)
    for col, a, fld in (("t", t, "time_unit"), ("x", x, "geometry"), ("y", y, "geometry"), ("p", p, "polarity")):
        if a.dtype.kind not in "biuf" or (a.dtype.kind == "f" and not np.all(np.isfinite(a) & (a == np.floor(a)))):
            i = 0 if a.dtype.kind not in "biuf" or not len(a) else _first(~(np.isfinite(a) & (a == np.floor(a))))
            out.setdefault(fld, Verdict(fld, VIOLATED, source="decoded array", reason=f"decoded {col} is not integral",
                                        witness=dict(event=i, dtype=str(a.dtype), value=str(a[i]) if len(a) else None)))
    if "polarity" not in out and len(p):
        one, zero = p == 1, p == 0
        neg = np.zeros(len(p), bool) if p.dtype.kind in "bu" else p == -1
        if not ((one | zero).all() or (one | neg).all()):
            i = _first(~(one | (neg if neg.any() and not zero.any() else zero)))
            out["polarity"] = Verdict("polarity", VIOLATED, source="decoded array", reason="decoded polarity is outside {0, 1} and {-1, 1}",
                                      witness=dict(event=i, dtype=str(p.dtype), decoded_p=p[i].item()))
    if "geometry" not in out:
        bad = _outside(x, y, limit)
        if bad.any():
            i = _first(bad)
            out["geometry"] = Verdict("geometry", VIOLATED, source="decoded array", value=None if limit is None else list(limit),
                                      reason="decoded coordinates fall outside [0, width) x [0, height)",
                                      witness=dict(event=i, x=x[i].item() if i < len(x) else None, y=y[i].item() if i < len(y) else None,
                                                   bound=None if limit is None else list(limit), out_of_range_events=int(bad.sum())))
    return out, lens


def check(arrays, geometry=None, *, path=None, ev=None, format=None, chip=None, convention=None):
    """Compare decoded ``t``, ``x``, ``y``, ``p`` with the evidence of ``path`` (or the given ``ev``) and return a :class:`Report`."""
    ev = ev if ev is not None else evidence(path, format=format, chip=chip, geometry=geometry, convention=convention)
    if isinstance(arrays, dict):
        t, x, y, p = (np.asarray(arrays[k]) for k in ("t", "x", "y", "p"))
    else:
        t, x, y, p = (np.asarray(a) for a in arrays)
    claimed = None if geometry is None else (int(geometry[0]), int(geometry[1]))
    local, lens = _local(t, x, y, p, ev.geometry or claimed)
    t, x, y, p = (np.nan_to_num(a).astype(np.int64) if a.dtype.kind in "biuf" else np.zeros(len(a), np.int64) for a in (t, x, y, p))
    ragged = len(set(lens.values())) > 1
    fields_ = {}
    fields_["geometry"] = _check_geometry(ev, x, y, claimed) if not ragged else local.get("geometry") or _check_geometry(ev, x[:0], y[:0], claimed)
    fields_["count"] = _check_count(ev, len(t))
    if ragged:
        why = "decoded columns have unequal lengths; rows cannot be aligned"
        for f in ("axes", "polarity", "time_unit", "time_origin", "ordering"):
            fields_[f] = Verdict(f, UNCHECKED, reason=why)
        for f, v in local.items():
            if f != "geometry":
                fields_[f] = v
        cols = dict(geometry="xy", count="txyp", polarity="p", time_unit="t")
        for f, v in fields_.items():
            v.scope = dict(extent="none", compared_events=0) if v.kind == UNCHECKED else dict(
                extent="whole", compared_events={c: lens[c] for c in cols[f]} if f != "count" else lens, decoded_events=lens, file_events=ev.count)
        return Report(path=ev.path, format=ev.format, fields=fields_, evidence=ev.summary(), bound=ev)
    if fields_["count"].kind == VIOLATED and ev.stored is not None and len(t):
        t64 = t.astype(np.int64)
        offs = sorted(set((ev.origins or {"stored": 0}).values()))
        i = max((_first_diff(t64 + off, ev.stored["t"]) or 0) for off in offs)
        if i < len(ev.stored["t"]):
            fields_["count"].witness.update(first_divergent_stored_event=_stored_event(ev, i))
    k = _aligned(ev, t, len(t))
    geom = ev.geometry or claimed
    fields_["axes"] = _check_axes(ev, x, y, k, geom)
    fields_["polarity"] = _check_polarity(ev, p, k)
    fields_["time_unit"], fields_["time_origin"] = _check_time(ev, t, k)
    fields_["ordering"] = _check_ordering(ev, t, k)
    for f, v in local.items():
        if fields_[f].kind != VIOLATED or f == "polarity":
            fields_[f] = v
    total = ev.count
    prefix = (ev.stored_scope or "").startswith("first")
    for f, v in fields_.items():
        if v.kind == UNCHECKED:
            v.scope = dict(extent="none", compared_events=0)
        elif f in ("geometry", "count") or v.source == "decoded array":
            v.scope = dict(extent="whole", compared_events=len(t), decoded_events=len(t), file_events=total)
        else:
            v.scope = dict(extent="prefix" if prefix or k < len(t) else "whole", compared_events=k, decoded_events=len(t), file_events=total)
    return Report(path=ev.path, format=ev.format, fields=fields_, evidence=ev.summary(), bound=ev)


TIMED = ("geometry", "polarity", "time_unit", "time_origin")
COUNTS = ("geometry", "polarity")
SHIPS = ("geometry", "polarity", "time_unit", "count")
REQUIRES = {"event_count": COUNTS, "frame": COUNTS, "count_image": COUNTS, "voxel": TIMED, "voxel_grid": TIMED,
            "event_frame_bins": TIMED, "time_surface": TIMED, "hats": TIMED, "archive": SHIPS, "convert": SHIPS}


def _identity(data):
    return dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())


def identity(path):
    """A file's size and SHA-256."""
    with open(path, "rb") as f:
        return _identity(f.read())


def _columns(events):
    if isinstance(events, dict):
        return {k: np.asarray(events[k]) for k in "txyp"}
    if isinstance(events, np.ndarray) and events.dtype.names:
        return {k: events[k] for k in "txyp"}
    if type(events).__name__ == "Tensor":
        from ._ops_torch import _cols
        return dict(zip("txyp", (c.detach().cpu().numpy() for c in _cols(events))))
    return {k: np.asarray(getattr(events, k)) for k in "txyp"}


def bind(report, *, events=None, geometry=None, source=None):
    """Tie a report to the events or file it guards; raises ``ValueError`` if the file changed since the report."""
    if source is not None:
        source = os.fspath(source)
        if report.subject == "file" and report.evidence.get("source") == identity(source):
            return report
        return read(source, contract="receipt")[1]
    ev = report.bound
    if ev is None:
        try:
            ev = evidence(report.path)
        except OSError as e:
            raise ValueError(f"contract for {report.path} cannot be checked against the events: {e}") from e
        if ev.source != report.evidence.get("source"):
            raise ValueError(f"contract for {report.path} cannot be checked against the events: the file changed since the report")
    if geometry is None and getattr(events, "geometry", None) is not None:
        geometry = events.geometry
    return check(_columns(events), None if geometry is None else tuple(geometry), ev=ev)


def enforce(report, operation, on_violation="refuse", needs=None, *, events=None, geometry=None, source=None):
    """Raise :class:`ContractViolation` for ``operation`` unless ``on_violation="receipt"``; returns the bound report."""
    if not isinstance(report, Report):
        raise TypeError(f"contract must be a contracts.Report (from contracts.check or contracts.read), not {type(report).__name__}")
    if on_violation not in ("refuse", "receipt"):
        raise ValueError(f"on_violation must be 'refuse' or 'receipt', not {on_violation!r}")
    if events is None and source is None:
        raise TypeError("enforce checks the report against what it guards: give events= or source=")
    report = bind(report, events=events, geometry=geometry, source=source)
    need = REQUIRES.get(needs or operation, TIMED)
    if on_violation == "refuse" and any(v.field in need for v in report.violations()):
        raise ContractViolation(report, operation, need)
    return report


def upstream(report, header=None):
    """The contract hops already in a header, oldest first."""
    given = (header or {}).get("event_vision_sdk.contracts")
    if given is not None:
        return json.loads(given) if isinstance(given, str) else list(given)
    ev = report.bound
    if ev is None:
        return []
    hops = _header_fields(ev.header).get("event_vision_sdk.contracts")
    return json.loads(hops) if hops else []


def carried(report, operation, preservation, upstream=()):
    """JSON for the header's ``event_vision_sdk.contracts``: the upstream hops plus this report."""
    return json.dumps([*upstream, dict(report.as_dict(), operation=operation, requires=list(REQUIRES[operation]), preservation=preservation)], default=str)


def read(path, *, contract="refuse", **open_kwargs):
    """``event_vision_sdk.read`` plus :func:`check`; returns ``(events, report)`` and raises on a violation when ``contract="refuse"``."""
    import event_vision_sdk as ue
    events = ue.read(path, **open_kwargs)
    fmt = open_kwargs.get("format")
    rep = check({k: np.asarray(getattr(events, k)) for k in "txyp"}, tuple(events.geometry), path=path, format=fmt, chip=open_kwargs.get("chip"), convention=open_kwargs.get("convention"))
    rep.subject = "file"
    if contract == "refuse":
        rep.raise_if_violated("read")
    return events, rep


def main(argv=None):
    """``python -m event_vision_sdk.contracts``: print a file's evidence, or with ``--contract`` its report."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m event_vision_sdk.contracts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ins = sub.add_parser("inspect")
    ins.add_argument("path")
    ins.add_argument("--contract", action="store_true")
    ins.add_argument("--format")
    ins.add_argument("--chip")
    ins.add_argument("--convention", choices=("jaer", "raw"))
    ins.add_argument("--decoded", help="npz with t, x, y, p and geometry to check instead of the SDK's own read")
    a = ap.parse_args(argv)
    if not a.contract:
        print(json.dumps(evidence(a.path, format=a.format, chip=a.chip, convention=a.convention).summary(), default=str, indent=1))
        return 0
    if a.decoded:
        z = np.load(a.decoded)
        geom = tuple(int(v) for v in z["geometry"]) if "geometry" in z else None
        rep = check({k: z[k] for k in "txyp"}, geom, path=a.path, format=a.format, chip=a.chip, convention=a.convention)
    else:
        kw = {k: v for k, v in (("format", a.format), ("chip", a.chip), ("convention", a.convention)) if v}
        _, rep = read(a.path, contract="receipt", **kw)
    print(json.dumps(rep.as_dict(), default=str, indent=1))
    return 0 if rep.ok else 3


if __name__ == "__main__":
    sys.exit(main())
