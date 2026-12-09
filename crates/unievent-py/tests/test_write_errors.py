import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import synth_events


def test_raw_name_alone_asks_for_format_not_the_cli_flag(tmp_path):
    with pytest.raises(ValueError) as e:
        ue.write(str(tmp_path / "x.raw"), synth_events(50))
    text = str(e.value)
    assert "format=" in text and "--to" not in text
    assert "evt2" in text and "evt21" in text and "evt3" in text
    assert not (tmp_path / "x.raw").exists()


@pytest.mark.parametrize("name", ["evt2", "evt21", "evt3"])
def test_raw_with_format_writes_and_reads_back(tmp_path, name):
    events = synth_events(300, seed=5)
    path = str(tmp_path / "x.raw")
    assert ue.write(path, events, format=name) > 0
    back = ue.read(path)
    assert len(back) == 300 and back.geometry == events.geometry
    assert np.array_equal(back["t"], events["t"])


def test_unknown_extension_names_format_and_lists_writers(tmp_path):
    with pytest.raises(ValueError, match=r"format=.*hdf5"):
        ue.write(str(tmp_path / "x.unknown"), synth_events(10))


def test_unknown_format_name_lists_writers(tmp_path):
    with pytest.raises(ValueError, match=r"no writer named 'nope'.*npy"):
        ue.write(str(tmp_path / "x.bin"), synth_events(10), format="nope")
