import json
import pickle
from types import SimpleNamespace

import pytest

from event_vision_sdk import _live
from event_vision_sdk.input import ContractMismatchError, Input, read_settings


def test_require_names_the_first_differing_key_and_both_values():
    want = Input(preset="rvt", bins=10, window_us=50_000)
    with pytest.raises(ContractMismatchError) as e:
        want.require(Input(preset="rvt", bins=5, window_us=50_000))
    assert e.value.key == "params.bins" and e.value.expected == 10 and e.value.found == 5
    assert "'params.bins'" in str(e.value) and "expected 10" in str(e.value) and "found 5" in str(e.value)
    with pytest.raises(ContractMismatchError, match="'window_us'"):
        want.require(Input(preset="rvt", bins=10, window_us=20_000))
    with pytest.raises(ContractMismatchError, match="'params.cutoff'.*<absent>"):
        Input(preset="rvt", cutoff=10).require(Input(preset="rvt"))
    assert want.require(Input(preset="rvt", bins=10, window_us=50_000)) is want


def test_stream_readers_ignore_downsample_and_anchor():
    Input(preset="rvt", anchor="label").require(Input(preset="rvt", anchor="rvt", downsample=2), reads_stream=True)
    with pytest.raises(ContractMismatchError, match="'anchor'"):
        Input(preset="rvt", anchor="label").require(Input(preset="rvt", anchor="rvt"))


def test_error_is_a_value_error_and_survives_a_pickle_round_trip():
    err = ContractMismatchError("params.preset", "rvt", "rvt_2024", context="ckpt")
    assert isinstance(err, ValueError)
    back = pickle.loads(pickle.dumps(err))
    assert type(back) is ContractMismatchError and str(back) == str(err) and back.key == "params.preset"


def test_saved_description_edited_after_load_names_the_key(tmp_path):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"weights")
    chosen = Input(preset="rvt", anchor="rvt")
    chosen.save(path, model="rvt")
    side = str(path) + ".input.json"
    card = json.load(open(side))
    card["input"]["params"]["preset"] = "rvt_2024"
    json.dump(card, open(side, "w"))
    assert read_settings(path)[0].params["preset"] == "rvt_2024"
    model = SimpleNamespace(checkpoint=str(path), input=chosen, settings_from_file=True)
    with pytest.raises(ContractMismatchError, match="load the checkpoint again.*'params.preset': expected 'rvt_2024', found 'rvt'"):
        _live._check_settings(model)
