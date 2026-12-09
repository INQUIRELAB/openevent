import json

import numpy as np

import event_vision_sdk as ue
from event_vision_sdk import contracts
from test_contracts import cols, evt21_file

CUT_HEAD = b"% format EVT21;height=100;width=100\n% end\n"


def planted(tmp_path):
    path = evt21_file(tmp_path / "planted.raw")
    a = cols(ue.read(str(path)))
    a["y"] = (a["y"] + 1024).astype(a["y"].dtype)
    rep = contracts.check(a, (1796, 1793), path=str(path))
    assert rep.fields["geometry"].kind == contracts.VIOLATED, rep.fields["geometry"]
    return a, (1796, 1793), rep


def clean(tmp_path):
    events, rep = contracts.read(str(evt21_file(tmp_path / "clean.raw")))
    assert rep.ok and [v.field for v in rep.unsettled()] == ["time_origin"], rep.as_dict()
    return events, rep


def refusal(call):
    try:
        call()
    except contracts.ContractViolation as e:
        return str(e)
    return ""


def kept(header):
    return json.loads(header["event_vision_sdk.contracts"])


def test_today_represent_refuses_a_violated_field_it_requires(tmp_path):
    a, geometry, rep = planted(tmp_path)
    for call in (lambda: ue.represent(a, "event_count", geometry=geometry, contract=rep),
                 lambda: ue.represent(a, "voxel", geometry=geometry, contract=rep),
                 lambda: ue.repr.count_image(a, geometry=geometry, contract=rep),
                 lambda: ue.repr.time_surface(a, geometry=geometry, contract=rep)):
        why = refusal(call)
        assert why.startswith("represent refused: geometry violated"), f"REPRESENT_MUST_REFUSE: {why!r}"


def test_today_represent_passes_a_candidate_and_a_field_it_does_not_require(tmp_path):
    events, rep = clean(tmp_path)
    for kind in ("event_count", "voxel", "time_surface"):
        assert np.array_equal(ue.represent(events, kind, contract=rep), ue.represent(events, kind)), kind
    cut = evt21_file(tmp_path / "cut.raw", header=CUT_HEAD)
    short, report = contracts.read(str(cut), contract="receipt")
    assert [v.field for v in report.violations()] == ["count"], report.as_dict()
    why = refusal(lambda: ue.represent(short, "event_count", contract=report))
    assert not why, f"REPRESENT_REFUSES_ONLY_WHAT_IT_REQUIRES: {why}"
    assert np.array_equal(ue.represent(short, "event_count", contract=report), ue.represent(short, "event_count"))


def test_today_archive_refuses_a_violated_source_and_receipt_keeps_the_report(tmp_path):
    a, geometry, rep = planted(tmp_path)
    out = tmp_path / "a.mcap"
    why = refusal(lambda: ue.archive.write(str(out), a, geometry=geometry, contract=rep))
    assert why.startswith("archive refused: geometry violated") and not out.exists(), f"ARCHIVE_MUST_REFUSE: {why!r}"
    cut = evt21_file(tmp_path / "cut.raw", header=CUT_HEAD)
    why = refusal(lambda: ue.archive.write(str(out), str(cut), contract=True))
    assert why.startswith("archive refused: count violated") and not out.exists(), f"ARCHIVE_MUST_REFUSE_A_FILE: {why!r}"
    ue.archive.write(str(out), str(cut), contract=True, on_violation="receipt")
    [hop] = ue.archive.inspect(str(out))["contracts"]
    assert hop["fields"]["count"]["kind"] == "violated" and hop["preservation"] == "byte_exact", hop


def test_today_archive_carries_a_candidate_only_report(tmp_path):
    path = evt21_file(tmp_path / "clean.raw")
    out = tmp_path / "a.mcap"
    ue.archive.write(str(out), str(path), contract=True)
    for mode in ("strict", "point_in_time", "salvage"):
        [hop] = ue.archive.inspect(str(out), mode).get("contracts", [None])
        assert hop and hop["ok"] and hop["fields"]["time_origin"]["kind"] == "candidate", f"ARCHIVE_MUST_KEEP_THE_REPORT: {mode} {hop}"
    assert np.array_equal(ue.read(str(out)).as_aos().records, ue.read(str(path)).as_aos().records)


def test_today_convert_refuses_before_writing_and_receipt_keeps_the_report(tmp_path):
    a, geometry, rep = planted(tmp_path)
    out = tmp_path / "out.raw"
    why = refusal(lambda: ue.write(str(out), a, geometry=geometry, format="evt21", contract=rep))
    assert why.startswith("convert refused: geometry violated") and not out.exists(), f"CONVERT_MUST_REFUSE: {why!r}"
    ue.write(str(out), a, geometry=geometry, format="evt21", contract=rep, on_violation="receipt")
    [hop] = kept(ue.open(str(out)).header)
    assert not hop["ok"] and hop["fields"]["geometry"]["kind"] == "violated" and hop["operation"] == "convert", hop


def test_today_convert_carries_a_candidate_only_report(tmp_path):
    events, rep = clean(tmp_path)
    out = tmp_path / "out.raw"
    ue.write(str(out), events, format="evt21", contract=rep)
    [hop] = kept(ue.open(str(out)).header)
    assert hop["ok"] and hop["fields"]["time_origin"]["kind"] == "candidate" and hop["preservation"] == "event_exact", f"CONVERT_MUST_KEEP_THE_REPORT: {hop}"
    assert len(ue.read(str(out))) == len(events)


def reversed_polarity(events):
    a = cols(events)
    a["p"] = (1 - a["p"]).astype(a["p"].dtype)
    return a


def test_today_a_clean_report_does_not_pass_events_it_does_not_describe(tmp_path):
    events, rep = clean(tmp_path)
    a, geometry = reversed_polarity(events), tuple(events.geometry)
    out, archived = tmp_path / "out.raw", tmp_path / "a.mcap"
    for name, call in (("represent", lambda: ue.represent(a, "event_count", geometry=geometry, contract=rep)),
                       ("represent", lambda: ue.repr.count_image(a, geometry=geometry, contract=rep)),
                       ("convert", lambda: ue.write(str(out), a, geometry=geometry, format="evt21", contract=rep)),
                       ("archive", lambda: ue.archive.write(str(archived), a, geometry=geometry, contract=rep))):
        why = refusal(call)
        assert why.startswith(f"{name} refused: polarity violated"), f"CONTRACT_MUST_BIND_TO_THE_EVENTS: {why!r}"
    assert not out.exists() and not archived.exists()


def test_today_a_stale_violated_report_does_not_refuse_corrected_events(tmp_path):
    _, _, stale = planted(tmp_path)
    events = ue.read(stale.path)
    a, geometry = cols(events), tuple(events.geometry)
    why = refusal(lambda: ue.represent(a, "event_count", geometry=geometry, contract=stale))
    assert not why, f"CONTRACT_MUST_RECHECK_CORRECTED_EVENTS: {why}"
    ue.write(str(tmp_path / "out.raw"), a, geometry=geometry, format="evt21", contract=stale)
    [hop] = kept(ue.open(str(tmp_path / "out.raw")).header)
    assert hop["ok"] and hop["evidence"]["source"] == contracts.identity(stale.path), f"CONTRACT_MUST_CARRY_THE_RECHECK: {hop}"
    ue.archive.write(str(tmp_path / "a.mcap"), a, geometry=geometry, contract=stale)


def test_today_a_file_report_is_bound_to_the_file_it_describes(tmp_path):
    path = evt21_file(tmp_path / "clean.raw")
    _, rep = contracts.read(str(path))
    cut = evt21_file(tmp_path / "cut.raw", header=CUT_HEAD)
    out = tmp_path / "a.mcap"
    why = refusal(lambda: ue.archive.write(str(out), str(cut), contract=rep))
    assert why.startswith("archive refused: count violated") and not out.exists(), f"FILE_REPORT_MUST_BIND_TO_ITS_SOURCE: {why!r}"
    _, bad = contracts.read(str(cut), contract="receipt")
    ue.archive.write(str(out), str(path), contract=bad)
    out.unlink()
    moved = tmp_path / "moved.raw"
    moved.write_bytes(path.read_bytes())
    ue.archive.write(str(out), str(moved), contract=rep)
    [hop] = ue.archive.inspect(str(out))["contracts"]
    assert hop["ok"] and hop["evidence"]["source"] == contracts.identity(str(moved)), f"FILE_REPORT_KEEPS_ITS_IDENTITY: {hop}"


def test_today_a_two_hop_write_keeps_both_reports(tmp_path):
    events, rep = clean(tmp_path)
    b, c, d = tmp_path / "b.raw", tmp_path / "c.raw", tmp_path / "d.raw"
    ue.write(str(b), events, format="evt21", contract=rep)
    second, rep_b = contracts.read(str(b))
    ue.write(str(c), second, format="evt21", contract=rep_b)
    hops = kept(ue.open(str(c)).header)
    assert [h["path"] for h in hops] == [rep.path, str(b)], f"WRITE_MUST_APPEND_THE_UPSTREAM_HOPS: {hops}"
    ue.write(str(d), second, format="evt21", contract=rep_b, header={"event_vision_sdk.contracts": ue.open(str(b)).header["event_vision_sdk.contracts"]})
    assert [h["path"] for h in kept(ue.open(str(d)).header)] == [rep.path, str(b)], "A_GIVEN_HEADER_LIST_IS_APPENDED_ONCE"
    archived = tmp_path / "c.mcap"
    ue.archive.write(str(archived), str(c), contract=True)
    hops = ue.archive.inspect(str(archived))["contracts"]
    assert [h["path"] for h in hops] == [rep.path, str(b), str(c)], f"ARCHIVE_MUST_APPEND_THE_UPSTREAM_HOPS: {hops}"
