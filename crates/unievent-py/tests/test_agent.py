import json
import os
import subprocess
import sys

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import agent

from conftest import synth_events

FIXTURES = os.environ.get("EVENT_VISION_SDK_AGENT_FIXTURES")


def valid(r):
    problems = agent.validate(r.receipt if isinstance(r, agent.Result) else r)
    assert problems == [], problems
    return r


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("agent")
    ev = synth_events(20000, w=640, h=480, seed=5)
    out = {"evt3": d / "wide.raw", "evt21": d / "wide21.raw", "npz": d / "wide.npz", "dat": d / "wide.dat"}
    ue.write_raw(str(out["evt3"]), ev, format="evt3")
    ue.write_raw(str(out["evt21"]), ev, format="evt21")
    out["evt21_320"] = d / "genx21.raw"
    ue.write_raw(str(out["evt21_320"]), synth_events(20000, w=320, h=320, seed=8), format="evt21")
    ue.write(str(out["npz"]), ev, format="npz")
    ue.write_dat(str(out["dat"]), ev)
    out["aedat4"] = d / "wide.aedat4"
    ue.write(str(out["aedat4"]), ev, format="aedat4")
    small = synth_events(3000, w=128, h=128, seed=6)
    out["aedat2"] = d / "dvs.aedat"
    ue.write(str(out["aedat2"]), small, format="aedat2")
    out["other"] = d / "other.raw"
    ue.write_raw(str(out["other"]), synth_events(20000, w=640, h=480, seed=7), format="evt3")
    cut = d / "cut.raw"
    cut.write_bytes(out["evt3"].read_bytes() + b"\x00")
    out["cut"] = cut
    out["dir"] = d
    return out


def test_agent_raw_receipt_declares_eof(files):
    r = agent.inspect(str(files["evt3"]))
    led = r.receipt["ledger"]
    assert [d["kind"] for d in led["declarations"]] == ["raw_eof"], "RECEIPT_MUST_CARRY_THE_RAW_EOF_DECLARATION"
    assert led["state"] == "unproven" and led["events_lost"] == {"lo": 0, "hi": None, "certainty": "unknown"}, "A_DECLARED_UNBOUNDED_END_IS_NOT_CLEAN_EXCEPT_DECLARED"
    assert r.receipt["outputs"]["events"] == 20000 and r.receipt["outputs"]["event_count_bound"]["lo"] == 20000
    valid(r)


def test_agent_geometry_is_the_file_geometry(files):
    r = agent.inspect(str(files["evt3"]), fingerprint=False)
    assert r.receipt["outputs"]["geometry"] == [640, 480], "RECEIPT_GEOMETRY_MUST_BE_WIDTH_BY_HEIGHT"
    g = r.receipt["inferred"]["geometry"]
    assert (g["value"], g["source"], g["settled"]) == ([640, 480], "header", True)
    assert r.receipt["inferred"]["format"]["source"] == "header"
    valid(r)


def test_agent_inferred_values_carry_provenance(files):
    r = agent.inspect(str(files["evt3"]), fingerprint=False).receipt
    assert {k: v["source"] for k, v in r["inferred"].items()} == {"format": "header", "geometry": "header", "sensor": "default",
                                                                  "time_base": "default"}, "INFERRED_MUST_CARRY_ITS_SOURCE"
    body = files["evt3"].read_bytes()
    end = body.index(b"% end\n") + 6
    head = b"".join(l + b"\n" for l in body[:end].split(b"\n") if l and not any(k in l for k in (b"width", b"height", b"geometry")))
    bare = files["dir"] / "bare.raw"
    bare.write_bytes(head + body[end:])
    r = agent.inspect(str(bare), fingerprint=False).receipt
    g = r["inferred"]["geometry"]
    assert r["outputs"]["geometry"] is None and r["outputs"]["occupied_extent"] == [640, 480], "OCCUPIED_EXTENT_IS_NOT_SENSOR_GEOMETRY"
    assert (g["value"], g["source"], g["basis"], g["settled"]) == (None, "inferred", "statistics", False)
    assert {"geometry": [640, 480]} in g["candidates"] and {"geometry": [1280, 720]} in g["candidates"]
    valid(r)
    rep = agent.represent(str(bare), "voxel").receipt
    assert rep["error"]["type"] == "ambiguous" and {"geometry": [1280, 720]} in rep["error"]["next"]["options"], rep["explain"]
    path = files["dir"] / "prov128.aedat"
    dvs128_file(path)
    told = agent.inspect(str(path), chip="dvs128", fingerprint=False).receipt
    assert told["inferred"]["chip"]["source"] == "caller" and told["inferred"]["geometry"]["source"] == "default", told["inferred"]
    guessed = agent.inspect(str(path), fingerprint=False).receipt["inferred"]["chip"]
    assert guessed["source"] == "inferred" and guessed["basis"] == "trial_decode" and len(guessed["candidates"]) > 1
    assert any(not c["decodes"] for c in guessed["candidates"])
    rd = agent.read(str(files["evt3"])).receipt["inferred"]
    assert rd["layout"]["source"] == "default" and rd["time_base"]["source"] == "default"
    forged = json.loads(json.dumps(r))
    forged["inferred"]["geometry"]["candidates"] = []
    assert any("candidate" in p for p in agent.validate(forged))


def test_agent_tool_failures_are_typed_receipts(files):
    outcomes = {}
    for name, call in {"missing": lambda: agent.inspect(str(files["dir"] / "nothing.raw")),
                       "params": lambda: agent.represent(str(files["evt3"]), "voxel", {"bins": "five"}),
                       "kind": lambda: agent.represent(str(files["evt3"]), "hologram"),
                       "unknown_arg": lambda: agent.read(str(files["evt3"]), colour=True),
                       "camera": lambda: agent.capture("camera:7", 1)}.items():
        try:
            outcomes[name] = call()
        except Exception as e:
            outcomes[name] = e
    leaked = {k: repr(v) for k, v in outcomes.items() if not isinstance(v, agent.Result)}
    assert not leaked, f"TOOL_EXCEPTION_LEAKED {leaked}"
    assert {k: v.receipt["error"]["type"] for k, v in outcomes.items()} == {
        "missing": "not_found", "params": "bad_argument", "kind": "bad_argument", "unknown_arg": "bad_argument", "camera": "unavailable"}
    for v in outcomes.values():
        assert not v.ok and v.value is None
        valid(v)


def dvs128_file(path, n=3000):
    rng = np.random.default_rng(9)
    x, y, p = rng.integers(0, 128, n), rng.integers(0, 128, n), rng.integers(0, 2, n)
    body = np.empty(n, [("a", ">i4"), ("t", ">i4")])
    body["a"], body["t"] = (y << 8) | (x << 1) | p, np.cumsum(rng.integers(1, 50, n))
    path.write_bytes(b"#!AER-DAT2.0\r\n# raw AE data\r\n" + body.tobytes())
    return x, y


def test_agent_aedat2_chip_is_inferred(files):
    path = files["dir"] / "plain128.aedat"
    x, y = dvs128_file(path)
    with pytest.raises(ue.ReadError):
        ue.open(str(path))
    r = agent.inspect(str(path))
    assert r.receipt["inferred"].get("chip", {}).get("value") == "dvs128", "AEDAT2_CHIP_MUST_BE_INFERRED"
    assert r.ok and r.receipt["inferred"]["chip"]["source"] == "inferred", r.explain
    g = r.receipt["inferred"]["geometry"]
    assert r.receipt["outputs"]["events"] == 3000 and r.receipt["outputs"]["geometry"] is None, "A_TRIAL_DECODED_GEOMETRY_IS_NOT_ONE_VALUE"
    assert (g["value"], g["basis"], g["settled"]) == (None, "trial_decode", False) and g["candidates"][0]["geometry"] == [128, 128], g
    assert "open_plan" not in r.receipt["inferred"]["chip"]["why"], "TRIAL_TEXT_MUST_NOT_REPEAT_THE_OPEN_PLAN_HINT"
    valid(r)
    got = agent.read(str(path)).value
    assert np.array_equal(got["x"], 127 - x) and np.array_equal(got["y"], y)


def test_agent_undeclared_davis_geometry_is_a_typed_question(files):
    path = files["dir"] / "plain_davis.aedat"
    path.write_bytes(files["aedat2"].read_bytes().replace(b"# AEChip: DAVIS event-vision-sdk\r\n", b"").replace(b"# event_vision_sdk.geometry: 128x128\r\n", b""))
    r = agent.inspect(str(path))
    options = r.receipt["error"]["next"]["options"]
    assert r.receipt["error"]["type"] == "ambiguous" and options and all(o["chip"] == "davis" for o in options), r.explain
    valid(r)
    told = agent.inspect(str(path), geometry=[346, 260])
    assert told.ok and told.receipt["inferred"]["chip"]["value"] == "davis" and told.receipt["outputs"]["events"] == 3000, told.explain
    valid(told)


def test_agent_convert_proves_the_round_trip(files):
    out = files["dir"] / "back.raw"
    r = agent.convert(str(files["npz"]), "evt2", out=str(out))
    assert r.ok, r.explain
    proof = r.receipt["outputs"]["proof"]
    assert proof["equal"] and proof["events_in"] == proof["events_out"] == 20000 and proof["sha256_in"] == proof["sha256_out"]
    assert r.receipt["outputs"]["lossless"] and r.receipt["outputs"]["output_ledger"]["state"] == "unproven"
    valid(r)
    refused = agent.convert(str(files["cut"]), "npz", out=str(files["dir"] / "cut.npz"))
    assert (refused.receipt["error"] or {}).get("type") == "loss_refused", "CONVERT_MUST_REFUSE_A_DAMAGED_INPUT"
    assert refused.receipt["ledger"]["damage"][0]["cause"] == "TruncatedStream"
    assert not (files["dir"] / "cut.npz").exists()
    valid(refused)


def test_agent_convert_carries_the_input_ledger(files):
    src = ue.read(str(files["cut"]), layout="soa", time_base="absolute").ledger
    for fmt in ("npz", "evt2", "dat"):
        r = agent.convert(str(files["cut"]), fmt, out=str(files["dir"] / f"carry.{fmt}"), allow_loss=True)
        assert r.receipt["status"] != "error", r.explain
        kept = ue.open(r.receipt["outputs"]["out"]).input_loss_chain
        assert kept == [src], f"CONVERT_MUST_PERSIST_THE_INPUT_LEDGER {fmt}"
        assert r.receipt["outputs"]["input_ledger_carried"]["round_trip"] is True
        valid(r)
    native = files["dir"] / "native.npz"
    ue.write(str(native), ue.read(str(files["cut"])), format="npz")
    kept = ue.open(str(native)).input_loss_chain
    assert kept == [ue.read(str(files["cut"])).ledger], "WRITER_MUST_SERIALIZE_THE_EVENTS_LEDGER"
    refused = agent.convert(str(files["cut"]), "npy", out=str(files["dir"] / "carry.npy"))
    assert (refused.receipt["error"] or {}).get("type") == "loss_refused", "CONVERT_MUST_REFUSE_A_TARGET_WITHOUT_ROOM"
    assert not (files["dir"] / "carry.npy").exists()
    valid(refused)
    dropped = agent.convert(str(files["cut"]), "npy", out=str(files["dir"] / "carry.npy"), allow_loss=True).receipt
    assert [d["kind"] for d in dropped["outputs"].get("declarations", [])] == ["input_ledger_dropped"] and not dropped["outputs"]["lossless"], dropped["explain"]
    valid(dropped)


def test_agent_loss_chain_keeps_every_hop(files):
    d = files["dir"]
    cut = ue.read(str(files["cut"]), layout="soa", time_base="absolute").ledger
    one = agent.convert(str(files["cut"]), "evt2", out=str(d / "hop1.raw"), allow_loss=True).receipt
    hop1 = ue.read(str(d / "hop1.raw"), layout="soa", time_base="absolute")
    assert ue.open(str(d / "hop1.raw")).input_loss_chain == [cut] and hop1.input_loss_chain == [cut], "LOSS_CHAIN_MUST_REACH_THE_FIRST_HOP"
    own = agent.ledger_section(hop1.ledger)
    assert hop1.ledger != cut and own["state"] == "unproven" and any((r["stage"], r["cause"]) == ("Capture", "Unknown") for r in own["records"]), "A_CARRIED_CHAIN_MUST_READ_AS_DECLARED_UNCERTAIN"
    assert ue.open(str(d / "hop1.raw")).own_loss_ledger == cut and hop1.own_loss_ledger == cut, "OWN_LOSSES_IS_THE_LAST_CHAIN_ENTRY"
    two = agent.convert(str(d / "hop1.raw"), "npz", out=str(d / "hop2.npz")).receipt
    assert two["error"] is None, ("LOSS_CHAIN_MUST_SURVIVE_EVERY_HOP", two["error"])
    assert two["status"] == "partial" and not two["ok"] and any((o["stage"], o["cause"]) == ("Capture", "Unknown") for o in two["coverage"]["omissions"]), "DECLARED_UNCERTAIN_CONVERT_MUST_NOT_BE_OK"
    rec = ue.open(str(d / "hop2.npz"))
    assert rec.input_loss_chain == [cut, hop1.ledger] and rec.own_loss_ledger == hop1.ledger, "LOSS_CHAIN_MUST_REACH_THE_SECOND_HOP"
    assert [h["hop"] for h in two["outputs"]["output_loss_chain"]] == [1, 2] and two["outputs"]["input_ledger_carried"]["hops"] == 2
    i = agent.inspect(str(d / "hop2.npz"), fingerprint=False).receipt
    assert [h["state"] for h in i["outputs"]["input_loss_chain"]] == ["unproven", "unproven"] and "Upstream" in i["explain"]
    for r in (one, two, i):
        valid(r)
    refused = agent.convert(str(d / "hop1.raw"), "npy", out=str(d / "hop1.npy")).receipt
    assert (refused["error"] or {}).get("type") == "loss_refused", "A_CHAIN_WITHOUT_ROOM_MUST_BE_REFUSED"
    ev = ue.read(str(files["cut"]))
    writers = {"write_raw": lambda p: ue.write_raw(p, ev, format="evt2"), "write_dat": lambda p: ue.write_dat(p, ev),
               "write": lambda p: ue.write(p, ev, format="aedat4")}
    for name, ext in (("write_raw", "raw"), ("write_dat", "dat"), ("write", "aedat4")):
        p = str(d / f"entry.{ext}")
        writers[name](p)
        assert ue.open(p).input_loss_chain == [ev.ledger], f"EVERY_WRITER_MUST_PERSIST_THE_CHAIN {name}"
    ue.write_raw(str(d / "chain2.raw"), ue.read(str(d / "hop2.npz")), format="evt3")
    assert len(ue.open(str(d / "chain2.raw")).input_loss_chain) == 3, "LOSS_CHAIN_MUST_GROW_PER_HOP"
    head = (d / "chain2.raw").read_bytes().split(b"% end")[0].decode()
    line = next(l for l in head.splitlines() if l.startswith("% input_loss_ledger "))
    doc = json.loads(line[len("% input_loss_ledger "):])
    assert doc["schema"] == "event_vision_sdk.input_loss_chain" and doc["meaning"] and [h["hop"] for h in doc["hops"]] == [1, 2, 3]
    assert all(h["ledger"]["schema"] == "event_vision_sdk.ledger" and set(h["events_lost"]) == {"lo", "hi"} for h in doc["hops"]), "THIRD_PARTY_CHAIN_MUST_BE_SELF_DESCRIBING"


def test_agent_open_plan_reads_the_task(files):
    r = agent.open_plan(str(files["evt3"]), "read this file into a voxel grid for a depth model, 50 ms windows, 10 bins")
    o = r.receipt["outputs"]
    assert o["task_class"] == "voxel_model" and o["window_us"] == 50_000 and o["representation"]["params"]["bins"] == 10
    assert o["next"] == {"tool": "represent", "arguments": {"path": str(files["evt3"].resolve()), "kind": "voxel_grid",
                                                            "params": {"bins": 10, "interp": "bilinear", "polarity": "signed", "window_us": 50_000}}}
    valid(r)
    nxt = agent.TOOL_FUNCTIONS[o["next"]["tool"]](**o["next"]["arguments"])
    assert nxt.ok and nxt.value.shape[1:] == (10, 480, 640), nxt.explain
    valid(nxt)
    conv = agent.open_plan(str(files["aedat4"]), "convert this AEDAT4 to EVT2 and prove nothing was lost").receipt["outputs"]
    assert conv["next"] == {"tool": "convert", "arguments": {"path": str(files["aedat4"].resolve()), "format": "evt2"}}, "PLAN_MUST_TAKE_THE_TARGET_AFTER_TO"


def test_agent_plan_is_structured_and_never_narrows(files, monkeypatch):
    a = str(files["aedat4"])
    for task in ("convert this to the same format as reference.raw", "convert this to DAT then HDF5", "convert this to DAT for training",
                 "convert this and keep a copy next to backup_hdf5.npz"):
        r = agent.open_plan(a, task).receipt
        assert (r["error"] or {}).get("type") == "ambiguous" and r["error"]["next"]["candidates"], f"PLAN_MUST_NOT_NARROW {task}: {r['explain']}"
        valid(r)
    ok = agent.open_plan(a, "convert this AEDAT4 to EVT2 and prove nothing was lost").receipt
    assert ok["outputs"]["request"] == {"operation": "convert", "target": "evt2", "parameters": {}}, ok["outputs"].get("request")
    path = files["dir"] / "plan128.aedat"
    dvs128_file(path)
    r = agent.open_plan(str(path), "read this file into a voxel grid", chip="dvs128").receipt
    assert r["outputs"]["next"]["arguments"].get("chip") == "dvs128", "PLAN_MUST_FORWARD_OPEN_OPTIONS"
    nxt = agent.TOOL_FUNCTIONS[r["outputs"]["next"]["tool"]](**r["outputs"]["next"]["arguments"])
    assert nxt.ok, nxt.explain
    monkeypatch.setattr(agent, "WHOLE_READ_BYTES", 0)
    r = agent.open_plan(str(files["evt3"]), "read this file").receipt
    assert r["outputs"]["route"]["reader"] == "stream" and (r["outputs"]["next"] or {}).get("tool") != "read", "STREAM_ROUTE_MUST_NOT_SCHEDULE_A_WHOLE_READ"
    valid(r)
    monkeypatch.undo()
    r = agent.open_plan(str(files["cut"]), "read this file into a voxel grid").receipt
    verdicts = {v["cause"]: v["verdict"] for v in r["outputs"]["loss_verdicts"]}
    assert verdicts.get("TruncatedStream") == "bounded" and r["outputs"]["acquisition_completeness"] == "incomplete", r["outputs"]["loss_verdicts"]
    assert agent.open_plan(str(files["evt3"]), "read this file").receipt["outputs"]["loss_verdicts"][0]["verdict"] == "irrelevant"
    valid(r)


def test_agent_plan_keeps_every_coordinated_target(files):
    a = str(files["aedat4"])
    for task, want, kind in (("convert this to DAT and HDF5", ["dat", "hdf5"], "all_of"), ("convert this to DAT or HDF5", ["dat", "hdf5"], "one_of"),
                             ("convert this to dat, hdf5 and npz", ["dat", "hdf5", "npz"], "all_of"), ("convert this to DAT/HDF5", ["dat", "hdf5"], "one_of"),
                             ("export it as an npz or a csv", ["npz", "csv"], "one_of")):
        r = agent.open_plan(a, task).receipt
        cands = ((r["error"] or {}).get("next") or {}).get("candidates") or []
        assert (r["error"] or {}).get("type") == "ambiguous" and [c["target"] for c in cands] == want, f"PLAN_MUST_KEEP_EVERY_TARGET {task}: {r['explain']}"
        assert {c["wanted"] for c in cands} == {kind}, task
        valid(r)
    ok = agent.open_plan(a, "convert this AEDAT4 to EVT2 and prove nothing was lost").receipt
    assert ok["outputs"]["request"]["target"] == "evt2"


def test_agent_partial_delivery_is_never_ok(files):
    r = agent.read(str(files["cut"])).receipt
    assert r["status"] == "partial" and not r["ok"], "PARTIAL_DELIVERY_MUST_NOT_BE_OK"
    c = r["coverage"]
    assert (c["undecoded"], c["delivered"], c["complete"]) == (1, c["requested"] - 1, False) and r["explain"].startswith("PARTIAL")
    valid(r)
    w = agent.represent(str(files["evt3"]), "voxel", {"window_us": 1000}, max_windows=2).receipt
    assert w["status"] == "partial" and w["coverage"]["windows"] == {"requested": w["outputs"]["windows"]["seen"], "delivered": 2}
    valid(w)
    full = agent.read(str(files["evt3"])).receipt
    assert full["status"] == "ok" and full["ok"] and full["coverage"]["complete"]
    valid(full)
    ins = agent.inspect(str(files["cut"]), fingerprint=False).receipt
    assert ins["outputs"]["event_count_bound"] == {"lo": 20000, "hi": None, "certainty": "unknown"}
    forged = json.loads(json.dumps(full))
    forged["coverage"]["undecoded"] = 5
    assert any("coverage" in p for p in agent.validate(forged))
    forged = json.loads(json.dumps(r))
    forged["ok"], forged["status"] = True, "ok"
    assert any("partial" in p for p in agent.validate(forged))


def oog_file(files, key="evt3"):
    body = files[key].read_bytes()
    end = body.index(b"% end\n") + 6
    head = body[:end].decode().replace("640x480", "320x240").replace("height=480;width=640", "height=240;width=320")
    p = files["dir"] / f"oog_{key}.raw"
    p.write_bytes(head.encode() + body[end:])
    return p


def test_agent_every_omission_makes_partial(files):
    oog = oog_file(files)
    for r in (agent.read(str(oog)).receipt, agent.inspect(str(oog), fingerprint=False).receipt):
        assert r["status"] == "partial" and not r["ok"], f"OUT_OF_GEOMETRY_MUST_NOT_BE_OK {r['tool']}: {r['explain']}"
        hit = [o for o in r["coverage"]["omissions"] if o["cause"] == "OutOfGeometry"]
        assert hit and not hit[0]["requested"] and hit[0]["bytes"] == 0 and hit[0]["events"]["lo"] > 0
        assert r["coverage"]["events_omitted"]["lo"] == hit[0]["events"]["lo"] and r["coverage"]["undecoded"] == 0
        valid(r)
    full = agent.read(str(files["evt3"])).receipt
    forged = json.loads(json.dumps(full))
    rec = {"stage": "Decode", "cause": "OutOfGeometry", "events": {"lo": 5, "hi": 5, "certainty": "exact"}, "bytes": 0, "words": 0, "frames": 0,
           "packets": 0, "first_offset": None, "incident": [9, 0, 9], "declared": False}
    forged["ledger"].update(state="lossy", events_lost={"lo": 5, "hi": None, "certainty": "unknown"})
    forged["ledger"]["records"].append(rec)
    forged["ledger"]["damage"].append(rec)
    assert any("omission" in x for x in agent.validate(forged)), "VALIDATE_MUST_DERIVE_PARTIAL_FROM_THE_LEDGER"
    rp = agent.replay(str(files["evt21_320"]), speed=1.0, seconds=0.05).receipt
    assert rp["coverage"] is not None and rp["status"] == "ok", "CAPTURE_AND_REPLAY_MUST_REPORT_COVERAGE"
    stops = [(o["cause"], o["requested"]) for o in rp["coverage"]["omissions"]]
    assert stops == ([("RequestedStop", True)] if rp["outputs"]["events"] < 20000 else []), stops
    valid(rp)
    cap = agent.capture(f"replay:{files['evt21_320']}", 0.05, out=str(files["dir"] / "cap_cov.raw")).receipt
    assert cap["coverage"] is not None and cap["status"] == "ok", "CAPTURE_MUST_REPORT_COVERAGE"
    valid(cap)
    wide = agent.replay(str(oog_file(files, "evt21")), speed=1000.0).receipt
    assert wide["status"] == "partial" and any(o["cause"] == "OutOfGeometry" for o in wide["coverage"]["omissions"]), "REPLAY_OMISSION_MUST_BE_PARTIAL"
    valid(wide)
    forged = json.loads(json.dumps(rp))
    forged["coverage"] = None
    assert agent.validate(forged), "VALIDATE_MUST_REQUIRE_REPLAY_COVERAGE"


def test_agent_receipts_are_typed_per_tool(files):
    r = agent.inspect(str(files["evt3"]), fingerprint=False).receipt
    assert agent.validate(r) == []
    for keys, bad in ((("outputs", "events"), -1), (("outputs", "geometry"), [640]), (("timings", "phases", "scan"), -0.5),
                      (("outputs", "event_count_bound"), {"lo": 20000, "hi": 19999, "certainty": "between"}),
                      (("outputs", "event_count_bound"), {"lo": 20000, "hi": 20005, "certainty": "between"}),
                      (("ledger", "events_lost"), {"lo": 0, "hi": None, "certainty": "exact"})):
        forged = json.loads(json.dumps(r))
        node = forged
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = bad
        assert agent.validate(forged), f"RECEIPT_MUST_BE_TYPED_PER_TOOL {keys} = {bad}"
    forged = json.loads(json.dumps(agent.represent(str(files["evt3"]), "hologram").receipt))
    forged["error"].update(type="ambiguous", next={"options": []})
    assert any("candidates" in p for p in agent.validate(forged)), "AMBIGUOUS_MUST_LIST_CANDIDATES"
    c = agent.compare([str(files["evt3"]), str(files["cut"])]).receipt
    ledgers = [f["ledger"] for f in c["outputs"]["files"]]
    assert [d["kind"] for d in ledgers[0]["declarations"]] == ["raw_eof"] and not ledgers[0]["damage"] and ledgers[1]["damage"], "COMPARE_MUST_KEEP_EACH_LEDGER"
    assert c["ledger"]["state"] == "unproven" and c["status"] == "partial"
    valid(c)
    rp = agent.replay(str(files["evt21"]), seconds=0.2).receipt
    assert "frame period" not in rp["explain"]
    valid(rp)


def test_agent_read_consumers_hold_the_decoded_events(files):
    r = agent.read(str(files["evt21"]))
    assert r.ok and r.receipt["outputs"]["sha256"] == r.receipt["outputs"]["consumer_sha256"]
    assert set(r.value) == {"t", "x", "y", "p"} and len(r.value["t"]) == 20000
    valid(r)


def test_agent_validate_catches_an_inconsistent_ledger(files):
    r = agent.inspect(str(files["evt3"]), fingerprint=False).receipt
    forged = json.loads(json.dumps(r))
    forged["ledger"]["declarations"] = []
    assert any("disagrees with the declarations" in p for p in agent.validate(forged)), "VALIDATE_MUST_CATCH_A_RECORD_WITHOUT_ITS_DECLARATION"
    forged = json.loads(json.dumps(r))
    forged["outputs"]["geometry"] = [480]
    assert agent.validate(forged)
    forged = json.loads(json.dumps(r))
    del forged["explain"]
    assert agent.validate(forged)


def test_agent_compare_groups_one_acquisition_across_formats(files):
    r = agent.compare([str(files[k]) for k in ("evt3", "evt21", "npz", "dat", "other")])
    assert r.ok, r.explain
    groups = r.receipt["outputs"]["groups"]
    assert sorted(len(g["files"]) for g in groups) == [1, 4]
    valid(r)


def test_agent_replay_and_capture(files):
    r = agent.replay(str(files["evt21_320"]), seconds=0.5)
    assert r.ok and r.receipt["outputs"]["events"] > 0, r.explain
    valid(r)
    c = agent.capture(f"replay:{files['evt21_320']}", 0.5, out=str(files["dir"] / "cap.raw"))
    assert c.ok and c.receipt["outputs"]["recorded"]["bytes"] > 0, c.explain
    valid(c)
    other = agent.replay(str(files["evt3"]), seconds=0.1)
    assert other.receipt["error"]["type"] == "unsupported" and other.receipt["error"]["next"]["tool"] == "convert"


def test_agent_diagnose_names_the_damage(files):
    r = agent.diagnose(str(files["cut"]))
    assert r.ok, r.explain
    causes = [f["cause"] for f in r.receipt["outputs"]["findings"] if f["severity"] in ("loss", "damage")]
    assert causes == ["TruncatedStream"] and "TruncatedStream" in r.explain
    valid(r)


def mcp(lines, env=None):
    p = subprocess.run([sys.executable, "-m", "event_vision_sdk.mcp_server", "--workdir", env], input="".join(json.dumps(m) + "\n" for m in lines),
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return [json.loads(line) for line in p.stdout.splitlines()]


def test_agent_mcp_stdio_lists_and_calls_tools(files):
    replies = mcp([{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                                                     "clientInfo": {"name": "t", "version": "0"}}},
                   {"jsonrpc": "2.0", "method": "notifications/initialized"},
                   {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                   {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "inspect", "arguments": {"path": str(files["evt3"])}}},
                   {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "inspect", "arguments": {"path": "/no/such.raw"}}},
                   {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "teleport", "arguments": {}}},
                   {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "read", "arguments": {"path": str(files["evt3"]), "colour": 1}}}],
                  str(files["dir"] / "mcp"))
    assert [m["id"] for m in replies] == [1, 2, 3, 4, 5, 6]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18" and "tools" in replies[0]["result"]["capabilities"]
    tools = replies[1]["result"]["tools"]
    assert sorted(t["name"] for t in tools) == sorted(agent.TOOLS)
    assert all(t["inputSchema"]["type"] == "object" and t["outputSchema"]["properties"]["schema"]["const"] == "event_vision_sdk.receipt" for t in tools)
    ok, missing = replies[2]["result"], replies[3]["result"]
    assert ok["isError"] is False and json.loads(ok["content"][0]["text"]) == ok["structuredContent"]
    valid(ok["structuredContent"])
    assert missing["isError"] is True and missing["structuredContent"]["error"]["type"] == "not_found", "MCP_ERROR_MUST_BE_A_TYPED_RECEIPT"
    assert replies[4]["error"]["code"] == -32602
    assert replies[5]["result"]["isError"] and replies[5]["result"]["structuredContent"]["error"]["type"] == "bad_argument"


def test_agent_cli_receipt_matches_python(files, cli):
    p = subprocess.run([cli, "info", str(files["evt3"]), "--receipt"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    c = json.loads(p.stdout)
    valid(c)
    r = agent.inspect(str(files["evt3"])).receipt
    for k in ("events", "t_first", "t_last", "duration", "geometry", "event_count_bound", "time_unit"):
        assert c["outputs"][k] == r["outputs"][k], k
    for k in ("state", "events_lost", "declarations", "records", "damage", "anomalies"):
        assert c["ledger"][k] == r["ledger"][k], k
    out = files["dir"] / "cli_back.raw"
    p = subprocess.run([cli, "convert", str(files["npz"]), str(out), "--to", "evt2", "--receipt"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    c = json.loads(p.stdout)
    valid(c)
    py = agent.convert(str(files["npz"]), "evt2", out=str(files["dir"] / "py_back.raw")).receipt
    assert c["outputs"]["proof"]["sha256_in"] == py["outputs"]["proof"]["sha256_in"] and c["outputs"]["proof"]["equal"]


def headline():
    if not FIXTURES:
        return []
    with open(FIXTURES) as f:
        return list(json.load(f).items())


@pytest.mark.skipif(not FIXTURES, reason="set EVENT_VISION_SDK_AGENT_FIXTURES to the headline recordings' JSON")
@pytest.mark.parametrize("name,fx", headline(), ids=[n for n, _ in headline()])
def test_agent_every_tool_on_the_headline_recordings(name, fx, tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_VISION_SDK_AGENT_WORKDIR", str(tmp_path))
    p = fx["path"]
    opts = fx.get("caller", {})
    if opts:
        amb = valid(agent.inspect(p)).receipt
        low = lambda o: {k: str(v).lower() for k, v in o.items()}
        assert amb["error"]["type"] == "ambiguous" and low(opts) in [low(o) for o in amb["error"]["next"]["options"]], amb["explain"]
    seen = {}
    ins = valid(agent.inspect(p, **opts)).receipt
    want = fx.get("status", "ok")
    assert ins["status"] == want, ins["explain"]
    o = ins["outputs"]
    assert (o["format"], o["geometry"], o["events"], ins["ledger"]["state"]) == (fx["format"], fx["geometry"], fx["events"], fx["state"])
    assert {k: v["value"] for k, v in ins["inferred"].items() if k in fx["inferred"]} == fx["inferred"]
    seen["inspect"] = ins
    plan = valid(agent.open_plan(p, "read this file into a voxel grid for a depth model", **opts)).receipt
    assert plan["ok"] and plan["outputs"]["next"]["tool"] == "represent"
    for consumer in agent.CONSUMERS:
        r = valid(agent.read(p, consumer, **opts)).receipt
        assert r["status"] == want and r["outputs"]["events"] == fx["events"] and r["outputs"]["sha256"] == r["outputs"]["consumer_sha256"], r["explain"]
    rep = valid(agent.represent(p, "voxel", **opts)).receipt
    assert rep["status"] == want and rep["outputs"]["shape"] == [5, fx["geometry"][1], fx["geometry"][0]], rep["explain"]
    conv = valid(agent.convert(p, "npz", input_format=opts.get("format"))).receipt
    assert (conv["status"] != "error") == fx["convertible"], conv["explain"]
    if conv["status"] != "error":
        assert conv["outputs"]["proof"]["equal"] and conv["outputs"]["proof"]["events_out"] == fx["events"]
        os.remove(conv["outputs"]["out"])
    else:
        assert conv["error"]["type"] == "loss_refused"
    dia = valid(agent.diagnose(p, **opts)).receipt
    assert dia["ok"] and dia["outputs"]["events"] == fx["events"]
    led = valid(agent.ledger(p, **opts)).receipt
    shape = lambda x: (x["state"], x["events_lost"], [(r["stage"], r["cause"], r["declared"]) for r in x["records"]], x["anomalies"])
    assert led["ok"] and shape(led["ledger"]) == shape(ins["ledger"])
    rp = valid(agent.replay(p, seconds=0.3)).receipt
    assert rp["ok"] == (fx["format"] == "EVT21") and (rp["ok"] or rp["error"]["type"] == "unsupported")
