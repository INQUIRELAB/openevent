"""Whole HDF5 reads preserve native fields, owned views and loss accounting."""
import sys
import gc
import json
import os
from pathlib import Path
import re

import numpy as np
import pytest

import event_vision_sdk as ue


FIELDS = ("x", "y", "p", "t")
FIXTURES = Path(__file__).resolve().parents[2] / "unievent-hdf5" / "fixtures"
REF_ROOT = Path(os.environ.get("EVENT_VISION_SDK_REF_DIR") or "/nonexistent")
EVCD = np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("pad", "<u2"), ("t", "<i8")])
CAMPAIGN = ["sparklers", "200_jets_at_200hz", "80_balls", "hand_spinner"]
# Explicit contracts prevent an added malformed fixture from being treated as a
# supported recording. Unknown fixtures require an expected decode or error here.
COMMITTED = {"tiny_1.hdf5": {"geometry": (1280, 720), "events": [(503, 145, 1, 1000)]},
             "tiny_1_triggers.hdf5": {"geometry": (1280, 720), "events": [(503, 145, 1, 1000)], "triggers": 3}}
SYNTHETIC = ["random_100k", "rows_70k", "gaps_50k", "same_40k", "tiny_1",
             "tiny_3", "tiny_5", "exact_chunk", "chunk_plus_1"]
CASES = [(path.stem, path, None) for path in sorted(FIXTURES.rglob("*.hdf5"))]
CASES += [(name, REF_ROOT / "data_extra/hdf5" / f"{name}.hdf5", REF_ROOT / "out" / f"{name}.evcd")
          for name in CAMPAIGN]
CASES += [(f"synthetic_{name}", REF_ROOT / "data_extra/hdf5_synth" / f"{name}.hdf5",
           REF_ROOT / "data_extra/hdf5_synth" / f"{name}.ref.evcd") for name in SYNTHETIC]


def test_hdf5_whole_covers_fixture_manifest():
    manifest = (Path(__file__).resolve().parents[3] / "fixtures.toml").read_text()
    external = set(re.findall(r'"(data_extra/hdf5[^" ]*\.hdf5)"', manifest))
    covered = {f"data_extra/hdf5/{name}.hdf5" for name in CAMPAIGN}
    covered.update(f"data_extra/hdf5_synth/{name}.hdf5" for name in SYNTHETIC)
    assert external == covered, "add explicit decode/error contracts for every manifest HDF5 input"
    assert set(COMMITTED) == {path.name for path in FIXTURES.rglob("*.hdf5")}


def assert_record_layout(records):
    assert records.dtype.names == FIELDS
    assert records.dtype.itemsize == 16
    assert [records.dtype.fields[f][1] for f in FIELDS] == [0, 2, 4, 8]
    assert [records.dtype.fields[f][0] for f in FIELDS] == [
        np.dtype("<u2"), np.dtype("<u2"), np.dtype("<i2"), np.dtype("<i8")]
    assert not records.flags.writeable and records.base is not None
    assert not np.any(records.view(np.uint8).reshape(-1, 16)[:, 6:8])


def ledger_state(ledger):
    return json.loads(ledger.to_json())


@pytest.mark.parametrize("name,path,packed", CASES, ids=[c[0] for c in CASES])
@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_hdf5_whole_fields_ownership_and_ledger(name, path, packed):
    if packed is not None and not (REF_ROOT / "data").is_dir():
        pytest.skip(f"no reference data for {name} (set EVENT_VISION_SDK_REF_DIR)")
    assert path.is_file(), f"required HDF5 input missing: {path}"
    recording = ue.open(str(path))
    default = recording.read()
    columns = recording.read(layout="soa")
    assert default.layout == "aos" and columns.layout == "soa"
    assert default.geometry == columns.geometry == recording.geometry
    assert recording.file_size == path.stat().st_size
    records = default.records
    assert_record_layout(records)
    if packed is None:
        assert path.name in COMMITTED, f"add an explicit fixture contract: {path.name}"
        contract = COMMITTED[path.name]
        assert recording.geometry == contract["geometry"]
        expected = np.array(contract["events"], dtype=ue.EVENT_DTYPE)
        counted = [r.events for r in recording.ledger().records if r.cause == "UnsupportedEventClass"]
        assert counted == ([ue.Interval(contract["triggers"], contract["triggers"])] if "triggers" in contract else []), counted
    else:
        assert packed.is_file(), f"required independent packed reference missing: {packed}"
        assert packed.stat().st_size % EVCD.itemsize == 0
        expected = np.memmap(packed, dtype=EVCD, mode="r")
    assert len(records) == len(columns) == len(expected) > 0
    for field in FIELDS:
        native = getattr(columns, field)
        assert not native.flags.writeable and native.base is not None
        np.testing.assert_array_equal(records[field], native, err_msg=field)
        np.testing.assert_array_equal(records[field], expected[field], err_msg=field)
    before = ledger_state(default.ledger)
    assert before == ledger_state(columns.ledger) == ledger_state(recording.ledger())
    assert default.ledger.acquisition == columns.ledger.acquisition < 2**63
    assert default.ledger.records == columns.ledger.records
    # Streaming still uses the worker. Compare it incrementally with the final
    # whole-file owner, avoiding an independent concatenate in the test.
    stream = recording.stream()
    offset = 0
    for chunk in stream:
        assert_record_layout(chunk)
        for field in FIELDS:
            np.testing.assert_array_equal(chunk[field], records[field][offset:offset + len(chunk)])
        offset += len(chunk)
    assert offset == len(records)
    assert stream.stats["bytes_read"] == path.stat().st_size
    assert ledger_state(stream.ledger()) == before
    assert ledger_state(recording.ledger()) == before
    assert not any(len(v) for v in stream.triggers().values())
    # Keep a small borrowed view while both Events owners are destroyed, then
    # force another whole read to reuse any released pooled allocations.
    held = records[:min(len(records), 50_000)]
    held_bytes = held.tobytes()
    del records, default, columns, native
    gc.collect()
    replacement = recording.read(prefetch=2)
    assert len(replacement) == len(expected)
    assert ledger_state(replacement.ledger) == before
    assert not held.flags.writeable and held.base is not None
    assert held.tobytes() == held_bytes


@pytest.mark.parametrize("layout", ["aos", "soa"])
def test_hdf5_stream_close_before_first_pull_and_after_one_slice(layout):
    recording = ue.open(str(FIXTURES / "tiny_1.hdf5"))
    complete = recording.read()
    stream = recording.stream(layout=layout)
    stream.close()
    assert stream.done and list(stream) == []
    assert stream.stats["bytes_read"] == 0
    assert any(r.cause == "CoverageGap" for r in stream.ledger().records)
    assert stream.ledger().acquisition == complete.ledger.acquisition < 2**63
    stream = recording.stream(layout=layout, n_events=1)
    assert len(next(stream)) == 1
    stream.close()
    assert stream.done and list(stream) == []
    assert any(r.cause == "CoverageGap" for r in stream.ledger().records)
    assert stream.ledger().acquisition == complete.ledger.acquisition
    assert len(recording.read()) == 1


@pytest.mark.parametrize("layout", ["aos", "soa"])
def test_hdf5_unsupported_compound_schema_is_still_refused(tmp_path, layout):
    # Same mutation as the existing Rust today_reordered_compound_members_are_refused.
    data = bytearray((FIXTURES / "tiny_1.hdf5").read_bytes())
    x = data.index(b"x\0\0\0\0\0\0\0\0\0\0\0")
    y = data.index(b"y\0\0\0\0\0\0\0\x02\0\0\0", x, x + 128)
    data[x + 8], data[y + 8] = 2, 0
    path = tmp_path / "wrong_schema.hdf5"
    path.write_bytes(data)
    with pytest.raises(ue.ReadError, match="CD/events compound members"):
        ue.open(str(path)).read(layout=layout)


def test_hdf5_corrupt_superblock_is_still_refused(tmp_path):
    path = tmp_path / "truncated.hdf5"
    path.write_bytes(b"\x89HDF\r\n\x1a\n")
    with pytest.raises(ue.ReadError):
        ue.open(str(path))
