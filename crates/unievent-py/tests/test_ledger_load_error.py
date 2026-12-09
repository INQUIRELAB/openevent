import pytest
import event_vision_sdk as ue


def test_today_ledger_load_read_error(tmp_path):
    error = None
    try:
        ue.Ledger.load(str(tmp_path / "missing.json"))
    except OSError as caught:
        error = caught
    assert isinstance(error, ue.ReadError), "LEDGER_LOAD_MUST_RAISE_READ_ERROR: " + repr(error)


def test_ledger_invalid_json_is_value_error(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("bad")
    with pytest.raises(ValueError):
        ue.Ledger.load(str(path))
