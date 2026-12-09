import json
import pathlib

import numpy as np
import pytest

import event_vision_sdk as ue

RAW = pathlib.Path(__file__).resolve().parents[2] / "unievent-backend-genx320" / "fixtures" / "hand_wave2_slice.raw"


def columns(ev):
    return [np.asarray(ev[k]) for k in ("t", "x", "y", "p")]


def test_headerless_raw_opens_with_the_named_format(tmp_path):
    src = RAW.read_bytes()
    p = tmp_path / "noheader.raw"
    p.write_bytes(src[src.index(b"% end\n") + 6:])
    with pytest.raises(ue.ReadError) as e:
        ue.open(str(p))
    assert 'ue.open(path, format="evt21", geometry=(width, height))' in str(e.value), "HEADERLESS_ERROR_MUST_NAME_THE_CALL"
    rec = ue.open(str(p), format="evt21", geometry=(320, 320))
    assert rec.geometry == (320, 320), "HEADERLESS_RAW_MUST_TAKE_THE_CALLERS_GEOMETRY"
    assert dict(rec.header)["event_vision_sdk.caller.geometry"] == "320x320", "CALLER_VALUES_MUST_BE_MARKED"
    assert ue.open(str(p), format="evt21").geometry is None
    got = ue.read(str(p), format="evt21", geometry=(320, 320), layout="soa")
    want = ue.read(str(RAW), layout="soa")
    assert len(got) > 1000 and all(np.array_equal(a, b) for a, b in zip(columns(got), columns(want))), "HEADERLESS_RAW_MUST_DECODE_AS_NAMED"
    with pytest.raises(ue.ReadError, match="header declares EVT21"):
        ue.open(str(RAW), format="evt3")


def ref_file(rel):
    import os
    p = pathlib.Path(os.environ.get("EVENT_VISION_SDK_REF_DIR") or "/nonexistent") / rel
    if not p.exists():
        pytest.skip(f"{p} absent")
    return p


def test_cut_aedat4_returns_its_exact_prefix_and_declares_the_cut(tmp_path):
    src = ref_file("data_extra/aedat4/80_balls_LZ4.aedat4")
    data = src.read_bytes()
    cut = tmp_path / "cut.aedat4"
    cut.write_bytes(data[: int(len(data) * 0.55) + 3])
    got = ue.read(str(cut), layout="soa")
    want = ue.read(str(src), layout="soa")
    n = len(got)
    assert 0 < n < len(want) and all(np.array_equal(a, b[:n]) for a, b in zip(columns(got), columns(want))), "CUT_AEDAT4_MUST_RETURN_THE_EXACT_PREFIX"
    cuts = [r for r in got.ledger.records if r.cause == "TruncatedStream"]
    assert len(cuts) == 1 and cuts[0].bytes > 0 and not got.ledger.is_clean, "CUT_MUST_BE_DECLARED_WITH_ITS_OFFSET"
    assert "file_data_table_missing" in json.dumps(json.loads(got.ledger.to_json())), "CUT_AEDAT4_MUST_NAME_THE_MISSING_TABLE"
    assert len(ue.open(str(cut)).read()) == n
    with pytest.raises(ue.ReadError, match="past the end"):
        ue.read(str(cut), archive_mode="strict")
    with pytest.raises(ue.ReadError, match="past the end"):
        ue.open(str(cut), archive_mode="strict")


DND21_LIKE = "timestamp x y polarity label\n1000 0 0 1 1\n1004 345 259 0 0\n1004 12 200 1 1\n1010 100 5 0 0\n1015 300 100 1 0\n"


def test_csv_reads_past_an_extra_column_and_declares_it(tmp_path):
    p = tmp_path / "extra.txt"
    p.write_text(DND21_LIKE)
    got = ue.read(str(p), geometry=(346, 260), layout="soa")
    named = ue.read(str(p), geometry=(346, 260), drop_columns=["label"], layout="soa")
    assert len(got) == 5 and all(np.array_equal(a, b) for a, b in zip(columns(got), columns(named))), "CSV_MUST_READ_PAST_AN_EXTRA_COLUMN"
    assert json.loads(got.ledger.to_json())["declarations"] == json.loads(named.ledger.to_json())["declarations"] != [], "CSV_IGNORED_COLUMN_MUST_BE_DECLARED"
    assert dict(ue.open(str(p), geometry=(346, 260)).header)["csv.ignored_columns"] == "label", "CSV_IGNORED_COLUMN_MUST_BE_NAMED"
    with pytest.raises(ue.ReadError, match="refusing to discard"):
        ue.read(str(p), geometry=(346, 260), drop_columns=[])


def test_hdf5_writer_needs_no_libhdf5(tmp_path):
    ev = ue.read(str(RAW), layout="soa")
    out = tmp_path / "converted.hdf5"
    ue.write(str(out), ev, format="hdf5", geometry=ev.geometry)
    back = ue.read(str(out), layout="soa")
    assert len(back) == len(ev) > 1000 and all(np.array_equal(a, b) for a, b in zip(columns(back), columns(ev))), "HDF5_PLAIN_FILE_MUST_READ_BACK"
    h5py = pytest.importorskip("h5py")
    with h5py.File(out, "r") as h:
        assert (int(h["width"][()]), int(h["height"][()])) == ev.geometry
        assert all(np.array_equal(h[f"events/{k}"][:], np.asarray(ev[k])) for k in "txyp"), "HDF5_PLAIN_FILE_MUST_READ_IN_LIBHDF5"


def test_the_typed_tools_are_named_where_an_agent_looks(tmp_path):
    hint = "for a receipt with candidates: ue.agent.open_plan(path)"
    assert "event_vision_sdk.agent" in ue.__doc__ and "ue.diagnose(path)" in ue.__doc__, "DOCSTRING_MUST_NAME_THE_AGENT_TOOLS"
    assert "event_vision_sdk.agent" in repr(ue.formats()) and "event_vision_sdk.agent" in str(ue.formats()), "FORMATS_MUST_NAME_THE_AGENT_TOOLS"
    assert ue.formats() == list(ue.formats()) and all(isinstance(f, dict) for f in ue.formats())
    p = tmp_path / "noise.bin"
    p.write_bytes(b"\x01\x02" * 64)
    for call in (lambda: ue.open(str(tmp_path / "x.csv")), lambda: ue.read(str(p)), lambda: ue.open(str(RAW), format="evt3")):
        (tmp_path / "x.csv").write_text("t,x,y,p,score\n1,2,3,1,0.5\n")
        with pytest.raises(Exception) as e:
            call()
        assert str(e.value).strip().splitlines()[-1] == hint, f"ERROR_MUST_END_WITH_THE_AGENT_HINT: {e.value}"
    receipt = ue.diagnose(str(RAW)).receipt
    assert receipt["tool"] == "diagnose" and receipt["status"] == "ok", "TOP_LEVEL_DIAGNOSE_MUST_BE_THE_AGENT_TOOL"
    readme = pathlib.Path(__file__).resolve().parents[1] / "README.md"
    assert "evs.agent.open_plan" in readme.read_text().split("```")[1], "README_FIRST_BLOCK_MUST_NAME_THE_AGENT_TOOLS"


def test_cut_hdf5_returns_its_exact_prefix_and_declares_the_cut(tmp_path):
    src = ref_file("data_extra/hdf5/80_balls.hdf5")
    data = src.read_bytes()
    cut = tmp_path / "cut.hdf5"
    cut.write_bytes(data[: int(len(data) * 0.55) + 3])
    got = ue.read(str(cut), layout="soa")
    want = ue.read(str(src), layout="soa")
    n = len(got)
    assert 0 < n < len(want) and all(np.array_equal(a, b[:n]) for a, b in zip(columns(got), columns(want))), "CUT_HDF5_MUST_RETURN_THE_EXACT_PREFIX"
    cuts = [r for r in got.ledger.records if r.cause == "TruncatedStream"]
    assert len(cuts) == 1 and cuts[0].events == ue.Interval(len(want) - n, len(want) - n), "CUT_MUST_BE_DECLARED_WITH_ITS_OFFSET"
    with pytest.raises(ue.ReadError, match="truncated"):
        ue.read(str(cut), archive_mode="strict")
