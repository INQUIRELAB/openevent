"""Version 1 persistence compatibility through the installed wheel's public API."""
import json
from pathlib import Path

import pytest
import event_vision_sdk as ue


@pytest.mark.parametrize("entrypoint", ["from_json", "load"])
def test_v1_without_partition_recomputes_conservative_overlaps(tmp_path, entrypoint):
    # The book's ledger_json.py reproducer removes partition from a RAW reader's
    # persisted ledger. Its decoder losses and EOF used to be declared disjoint.
    raw = tmp_path / "lossy.raw"
    fixture = Path(__file__).parents[2] / "unievent-backend-genx320/fixtures/hand_wave2_slice.raw"
    raw.write_bytes(fixture.read_bytes() + ((1 << 60) | (400 << 43) | (5 << 32) | 1).to_bytes(8, "little"))
    original = ue.read(str(raw)).ledger
    value = json.loads(original.to_json())
    assert len(value.pop("partition")) >= 2
    assert value["overlaps"] == []
    text = json.dumps(value)
    if entrypoint == "load":
        path = tmp_path / "v1.json"
        path.write_text(text)
        restored = ue.Ledger.load(str(path))
    else:
        restored = ue.Ledger.from_json(text)
    output = json.loads(restored.to_json())
    assert output["partition"] == []
    assert output["incidents"] == value["incidents"]
    assert output["declarations"] == value["declarations"]
    assert len(output["overlaps"]) == 1
    assert ue.Ledger.from_json(restored.to_json()) == restored


def test_future_ledger_version_is_named():
    value = json.loads(ue.Ledger().to_json())
    value["version"] = 42
    with pytest.raises(ValueError, match="unsupported ledger JSON version 42"):
        ue.Ledger.from_json(json.dumps(value))


def test_explicit_partition_still_checks_overlap_integrity():
    value = json.loads(ue.Ledger().to_json())
    value["overlaps"] = [["1.0.1", "1.0.2"]]
    with pytest.raises(ValueError, match="ledger JSON overlap mismatch"):
        ue.Ledger.from_json(json.dumps(value))
