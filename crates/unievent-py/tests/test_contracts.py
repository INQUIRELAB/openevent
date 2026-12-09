import ast
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import contracts

SOURCE = Path(contracts.__file__).read_text()
TH0 = 369_297


def evt2_file(path, header=b"% evt 2.0\n% format EVT2;height=480;width=640\n% end\n"):
    words = []
    for k in range(6):
        words.append((0x8 << 28) | (TH0 + k))
        for j in range(5):
            x, y, p = 40 * j + k, 30 * k + j, (j + k) & 1
            words.append((p << 28) | ((7 * j) << 22) | (x << 11) | y)
    path.write_bytes(header + np.array(words, "<u4").tobytes())
    return path


def evt21_file(path, header=b"% format EVT21;height=320;width=320\n% end\n"):
    words = []
    for k in range(8):
        words.append((0x8 << 60) | ((TH0 + k) << 32))
        for j in range(4):
            x0, y, p = 32 * ((j + k) % 9), (37 * j + 11 * k) % 300, j & 1
            mask = (0x9 << (j + k)) | (1 << 31 - k)
            words.append((p << 60) | ((5 * j) << 54) | (x0 << 43) | (y << 32) | mask)
    path.write_bytes(header + np.array(words, "<u8").tobytes())
    return path


AEDAT2_HEAD = b"#!AER-DAT2.0\r\n# Data format is int32 address, int32 timestamp (8 bytes total)\r\n"


def aedat2_file(path):
    head = AEDAT2_HEAD
    rec = np.zeros((64, 2), ">i4")
    for i in range(64):
        x, y, p = (5 * i) % 128, (3 * i + 17) % 128, i & 1
        rec[i] = ((y << 8) | (x << 1) | p, 10 * i)
    path.write_bytes(head + rec.tobytes())
    return path


def cols(ev):
    return {k: np.asarray(getattr(ev, k)).copy() for k in "txyp"}


def kinds(rep):
    return {k: v.kind for k, v in rep.fields.items()}


def kill_suite(C, tmp):
    e2, e21, a2 = evt2_file(tmp / "a.raw"), evt21_file(tmp / "b.raw"), aedat2_file(tmp / "c.aedat")
    for path, kw in ((e2, {}), (e21, {}), (a2, dict(chip="dvs128"))):
        ev = ue.read(str(path), **kw)
        rep = C.check(cols(ev), tuple(ev.geometry), path=str(path), chip=kw.get("chip"))
        assert rep.ok, (path.name, [v.as_dict() for v in rep.violations()])
        assert kinds(rep)["axes"] == C.ESTABLISHED and kinds(rep)["count"] == C.ESTABLISHED, kinds(rep)

    ev = ue.read(str(e21))
    a = cols(ev)
    a["y"] = (a["y"] + 1024).astype(a["y"].dtype)
    rep = C.check(a, (1796, 1793), path=str(e21))
    g = rep.fields["geometry"]
    assert g.kind == C.VIOLATED and g.value == [320, 320], g
    assert g.witness["header"] == "% format EVT21;height=320;width=320" and g.witness["claimed"] == [1796, 1793], g.witness
    with pytest.raises(C.ContractViolation) as err:
        rep.raise_if_violated("represent")
    assert "geometry violated" in str(err.value) and "1796" in str(err.value)

    ev = ue.read(str(a2), chip="dvs128")
    a = cols(ev)
    half = {k: v[::2] for k, v in a.items()}
    c = C.check(half, (128, 128), path=str(a2)).fields["count"]
    assert c.kind == C.VIOLATED and c.value == 64 and c.witness["decoded"] == 32, c
    assert c.witness["first_divergent_stored_event"]["byte_offset"] == len(AEDAT2_HEAD) + 8, c.witness
    assert C.check(a, (128, 128), path=str(a2)).fields["count"].kind == C.ESTABLISHED
    undeclared = C.check(half, None, path=str(a2)).fields["count"]
    assert undeclared.kind != C.ESTABLISHED, undeclared

    first = C.check(cols(ue.read(str(e2))), (640, 480), path=str(e2)).fields["time_origin"]
    absolute = C.check(cols(ue.read(str(e2), time_base="absolute")), (640, 480), path=str(e2)).fields["time_origin"]
    assert first.kind == C.CANDIDATE and absolute.kind == C.CANDIDATE, (first, absolute)
    assert first.value == dict(origin="first_time_high", offset_us=TH0 << 6), first.value
    assert absolute.value == dict(origin="absolute", offset_us=0), absolute.value
    shifted = cols(ue.read(str(e2)))
    shifted["t"] = shifted["t"] + 12345
    assert C.check(shifted, (640, 480), path=str(e2)).fields["time_origin"].kind == C.VIOLATED

    swap = dict(a, x=a["y"], y=a["x"])
    ax = C.check(swap, (128, 128), path=str(a2)).fields["axes"]
    assert ax.kind == C.VIOLATED and ax.value == "x/y swapped", ax
    assert ax.witness["decoded_x"] == ax.witness["y"] and ax.witness["byte_offset"] >= len(AEDAT2_HEAD), ax.witness

    stripped = tmp / "s.raw"
    stripped.write_bytes(e21.read_bytes().split(b"% end\n", 1)[1])
    full = cols(ue.read(str(e21)))
    for claim in (None, (320, 320), (1280, 720)):
        g = C.check(full, claim, path=str(stripped), format="evt21").fields["geometry"]
        assert g.kind == C.CANDIDATE and len(g.candidates) >= 2, g
        assert g.reason.startswith("cannot be settled"), g
    small = C.check(full, (100, 100), path=str(stripped), format="evt21").fields["geometry"]
    assert small.kind == C.VIOLATED, small


def test_kill_suite(tmp_path):
    kill_suite(contracts, tmp_path)


PLANTS = {
    "count check disabled": ('    fields_["count"] = _check_count(ev, len(t))\n', '    fields_["count"] = Verdict("count", UNCHECKED)\n'),
    "swap check disabled": ("    if np.array_equal(dx, sy) and np.array_equal(dy, sx) and not np.array_equal(sx, sy):",
                            "    if False:"),
    "geometry witness missing": ('reason="claimed geometry differs from the file\'s own", witness=wit)', 'reason="claimed geometry differs from the file\'s own")'),
    "geometry candidate reported as established": ('return Verdict("geometry", CANDIDATE,', 'return Verdict("geometry", ESTABLISHED,'),
    "origin candidate reported as established": ('return unit, Verdict("time_origin", CANDIDATE,', 'return unit, Verdict("time_origin", ESTABLISHED,'),
    "fires on agreement": ("    if np.array_equal(dx, sx) and np.array_equal(dy, sy):\n        return Verdict(\"axes\", ESTABLISHED",
                           "    if False:\n        return Verdict(\"axes\", ESTABLISHED"),
}


@pytest.mark.parametrize("name", sorted(PLANTS))
def test_plant_is_caught(name, tmp_path, monkeypatch):
    old, new = PLANTS[name]
    assert SOURCE.count(old) == 1, name
    mutant = types.ModuleType("contracts_mutant")
    monkeypatch.setitem(sys.modules, "contracts_mutant", mutant)
    exec(compile(SOURCE.replace(old, new), "contracts_mutant", "exec"), mutant.__dict__)
    with pytest.raises(Exception):
        kill_suite(mutant, tmp_path)


def test_evidence_never_reads_through_the_sdk():
    tree = ast.parse(SOURCE)
    owners = set()
    for f in tree.body:
        for n in ast.walk(f):
            if (isinstance(n, ast.Import) and any(a.name.startswith("event_vision_sdk") for a in n.names)) or                     (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("event_vision_sdk")):
                owners.add(getattr(f, "name", "<module>"))
    assert owners == {"read"}, owners


def test_evidence_runs_without_the_sdk(tmp_path):
    path = evt21_file(tmp_path / "b.raw")
    code = ("import sys, importlib.util, json; sys.modules['event_vision_sdk'] = None\n"
            f"s = importlib.util.spec_from_file_location('c', {contracts.__file__!r}); c = importlib.util.module_from_spec(s); s.loader.exec_module(c)\n"
            f"print(json.dumps(c.evidence({str(path)!r}).summary(), default=str))")
    out = json.loads(subprocess.run([sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True).stdout)
    assert out["geometry"] == [320, 320] and out["count"] == len(ue.read(str(path))), out


def test_read_refuses_and_cli_reports(tmp_path):
    path = evt21_file(tmp_path / "b.raw")
    events, rep = contracts.read(str(path))
    assert rep.ok and len(events) == rep.fields["count"].value
    a = cols(events)
    np.savez(tmp_path / "bad.npz", t=a["t"][::2], x=a["x"][::2], y=a["y"][::2], p=a["p"][::2], geometry=np.array([320, 320]))
    run = subprocess.run([sys.executable, "-m", "event_vision_sdk.contracts", "inspect", "--contract", str(path), "--decoded", str(tmp_path / "bad.npz")],
                         capture_output=True, text=True)
    assert run.returncode == 3, run.stderr
    body = json.loads(run.stdout)
    assert body["schema"] == contracts.SCHEMA and body["fields"]["count"]["kind"] == "violated" and not body["ok"]
    ok = subprocess.run([sys.executable, "-m", "event_vision_sdk.contracts", "inspect", "--contract", str(path)], capture_output=True, text=True)
    assert ok.returncode == 0 and json.loads(ok.stdout)["ok"], ok.stderr


@pytest.mark.parametrize("head", [b"% format EVT21;height=320;width=320;endianness=legacy\n% end\n",
                                  b"% evt 2.1\n% format EVT21;height=320;width=320\n% endianness legacy\n% end\n"])
def test_evt21_legacy_word_order_from_header(tmp_path, head):
    native = evt21_file(tmp_path / "n.raw")
    body = np.frombuffer(native.read_bytes().split(b"% end\n", 1)[1], "<u8")
    legacy = tmp_path / "l.raw"
    legacy.write_bytes(head + ((body << np.uint64(32)) | (body >> np.uint64(32))).tobytes())
    want, got = contracts.evidence(str(native)), contracts.evidence(str(legacy))
    assert got.count == want.count and all(np.array_equal(got.stored[k], want.stored[k]) for k in "txyp"), (got.count, want.count)
    ev = ue.read(str(legacy))
    rep = contracts.check(cols(ev), tuple(ev.geometry), path=str(legacy))
    assert rep.ok and kinds(rep)["count"] == kinds(rep)["axes"] == contracts.ESTABLISHED, kinds(rep)


def test_nmnist_overflow_records_are_not_events(tmp_path):
    recs, want, wrap = [], [], 0
    for i in range(12):
        if i in (4, 9):
            recs.append(bytes([0, 240, 0, 0, 0]))
            wrap += 1 << 13
            continue
        t, x, y, p = (900 * i) % 8000, (3 * i) % 34, (5 * i) % 34, i & 1
        recs.append(bytes([x, y, (p << 7) | (t >> 16), (t >> 8) & 0xFF, t & 0xFF]))
        want.append((t + wrap, x, y, p, 5 * i))
    path = tmp_path / "o.bin"
    path.write_bytes(b"".join(recs))
    got = contracts.evidence(str(path), format="nmnist")
    assert got.count == 10 and [tuple(int(got.stored[k][i]) for k in "txyp") for i in range(10)] == [w[:4] for w in want], got.stored
    assert got.record_offsets.tolist() == [w[4] for w in want], got.record_offsets
    ev = ue.read(str(path), format="nmnist")
    rep = contracts.check(cols(ev), tuple(ev.geometry), path=str(path), format="nmnist")
    assert rep.ok and kinds(rep)["count"] == kinds(rep)["time_unit"] == contracts.ESTABLISHED, kinds(rep)


def evt3_file(path, words, head=b"% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n"):
    path.write_bytes(head + np.array(words, "<u2").tobytes())
    return path


TH, TL, AY, AX = 0x8000, 0x6000, 0x0000, 0x2000


def test_evt3_time_high_change_resets_time_low(tmp_path):
    path = evt3_file(tmp_path / "e.raw", [TH | 5, TL | 100, AY | 10, AX | (1 << 11) | 20, TH | 6, AX | 21, TH | 6, AX | 22,
                                          TL | 7, AX | 23, TH | 6, AX | 24])
    got = contracts.evidence(str(path)).stored["t"].tolist()
    assert got == [5 << 12 | 100, 6 << 12, 6 << 12, 6 << 12 | 7, 6 << 12 | 7], got
    ev = ue.read(str(path), time_base="absolute")
    rep = contracts.check(cols(ev), tuple(ev.geometry), path=str(path))
    assert rep.ok and kinds(rep)["time_unit"] == contracts.ESTABLISHED, kinds(rep)


def test_local_invariants_hold_when_the_file_is_unreadable(tmp_path):
    src = ue.read(str(evt2_file(tmp_path / "a.raw")))
    path = tmp_path / "c.aedat4"
    ue.write(str(path), src, format="aedat4")
    a = cols(ue.read(str(path)))
    good = contracts.check(a, (640, 480), path=str(path))
    assert good.ok and set(good.unchecked()) == {"count", "axes", "polarity", "time_unit", "time_origin", "ordering"}, kinds(good)
    body = good.as_dict()
    assert body["ok_means"].startswith("no detected violation") and body["unchecked"] == good.unchecked(), body
    cases = {"polarity": dict(a, p=np.full_like(a["p"], 5)), "count": dict(a, p=a["p"][:-1]),
             "geometry": dict(a, x=a["x"].astype(np.int64) - 700), "time_unit": dict(a, t=a["t"] + 0.5)}
    for fld, bad in cases.items():
        rep = contracts.check(bad, (640, 480), path=str(path))
        assert not rep.ok and rep.fields[fld].kind == contracts.VIOLATED and rep.fields[fld].witness, (fld, kinds(rep))
    stripped = tmp_path / "s.raw"
    stripped.write_bytes(evt21_file(tmp_path / "b.raw").read_bytes().split(b"% end\n", 1)[1])
    full = cols(ue.read(str(tmp_path / "b.raw")))
    neg = contracts.check(dict(full, y=full["y"].astype(np.int64) - 400), None, path=str(stripped), format="evt21").fields["geometry"]
    assert neg.kind == contracts.VIOLATED and neg.witness["y"] < 0, neg


def test_every_verdict_names_its_scope(tmp_path, monkeypatch):
    words = []
    for k in range(40):
        words += [TH | 9, TL | k, AY | 3, AX | (k & 1) << 11 | 7 + k]
    path = evt3_file(tmp_path / "p.raw", words)
    ev = ue.read(str(path), time_base="absolute")
    whole = contracts.check(cols(ev), tuple(ev.geometry), path=str(path))
    assert all(v.scope["extent"] == "whole" for v in whole.fields.values()), {k: v.scope for k, v in whole.fields.items()}
    monkeypatch.setattr(contracts, "EVT3_PREFIX_WORDS", 64)
    rep = contracts.check(cols(ev), tuple(ev.geometry), path=str(path))
    assert rep.ok, [v.as_dict() for v in rep.violations()]
    for fld in ("axes", "polarity", "time_unit", "time_origin", "ordering"):
        s = rep.fields[fld].scope
        assert s["extent"] == "prefix" and 0 < s["compared_events"] < s["file_events"] == 40, (fld, s)
    assert rep.fields["count"].scope == dict(extent="whole", compared_events=40, decoded_events=40, file_events=40), rep.fields["count"].scope
    blind = contracts.check(cols(ev), tuple(ev.geometry), path=str(path), format="aedat4")
    assert all(v.scope["extent"] == "none" for v in blind.fields.values() if v.kind == contracts.UNCHECKED)


@pytest.mark.parametrize("ext", ["raw", "aedat4"])
def test_polarity_is_checked_in_its_own_dtype(tmp_path, ext):
    path = evt21_file(tmp_path / "b.raw")
    if ext == "aedat4":
        path = tmp_path / "c.aedat4"
        ue.write(str(path), ue.read(str(tmp_path / "b.raw")), format="aedat4")
    a = cols(ue.read(str(path)))
    top = np.iinfo(np.uint64).max
    for p in (np.where(a["p"] > 0, np.uint64(1), np.uint64(top)), np.where(a["p"] > 0, 1.0, -1.0) * 2.0 ** 70):
        rep = contracts.check(dict(a, p=p), (320, 320), path=str(path))
        v = rep.fields["polarity"]
        assert not rep.ok and v.kind == contracts.VIOLATED and v.witness["decoded_p"] == p[v.witness["event"]].item(), v
    for p in (a["p"].astype(np.uint64), np.where(a["p"] > 0, 1, -1).astype(np.int8), a["p"].astype(np.float32)):
        rep = contracts.check(dict(a, p=p), (320, 320), path=str(path))
        assert rep.fields["polarity"].kind != contracts.VIOLATED, (p.dtype, rep.fields["polarity"])


@pytest.mark.parametrize("ext", ["raw", "aedat4"])
def test_unequal_columns_are_checked_at_their_own_lengths(tmp_path, ext):
    path = evt21_file(tmp_path / "b.raw")
    if ext == "aedat4":
        path = tmp_path / "c.aedat4"
        ue.write(str(path), ue.read(str(tmp_path / "b.raw")), format="aedat4")
    a = cols(ue.read(str(path)))
    n = len(a["t"])
    x = a["x"].astype(np.int64)
    x[-1] = 5000
    rep = contracts.check(dict(a, x=x, p=a["p"][:-1]), (320, 320), path=str(path))
    lens = dict(t=n, x=n, y=n, p=n - 1)
    assert rep.fields["count"].kind == contracts.VIOLATED and rep.fields["count"].witness == lens, rep.fields["count"]
    g = rep.fields["geometry"]
    assert g.kind == contracts.VIOLATED and g.witness["x"] == 5000 and g.witness["event"] == n - 1, g
    assert g.scope["compared_events"] == dict(x=n, y=n) and g.scope["decoded_events"] == lens, g.scope
    assert rep.fields["count"].scope["decoded_events"] == lens, rep.fields["count"].scope
    for fld in ("axes", "polarity", "time_unit", "time_origin", "ordering"):
        assert rep.fields[fld].kind == contracts.UNCHECKED and rep.fields[fld].scope["extent"] == "none", (fld, rep.fields[fld])
    p = a["p"].astype(np.int64)
    p[-1] = 7
    rep = contracts.check(dict(a, t=a["t"][:-2], p=p), (320, 320), path=str(path))
    v = rep.fields["polarity"]
    assert v.kind == contracts.VIOLATED and v.witness["event"] == n - 1 and v.scope["compared_events"] == dict(p=n), v
