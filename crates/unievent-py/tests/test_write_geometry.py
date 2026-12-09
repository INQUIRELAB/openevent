import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import synth_events


def test_npy_takes_the_events_own_geometry(tmp_path):
    events = synth_events(200, w=64, h=48, seed=2)
    path = str(tmp_path / "x.npy")
    assert ue.write(path, events) > 0
    back = ue.read(path, geometry=events.geometry)
    assert back.geometry == (64, 48) and np.array_equal(back["t"], events["t"])


def test_npy_read_without_geometry_names_the_argument_and_npz(tmp_path):
    path = str(tmp_path / "x.npy")
    ue.write(path, synth_events(50, w=64, h=48))
    with pytest.raises(Exception, match=r"carries no geometry.*geometry=\(width,height\).*\.npz"):
        ue.read(path)


def test_npz_keeps_geometry_without_the_argument(tmp_path):
    events = synth_events(100, w=64, h=48, seed=4)
    path = str(tmp_path / "x.npz")
    ue.write(path, events)
    assert ue.read(path).geometry == (64, 48)


def test_bare_columns_without_geometry_are_refused(tmp_path):
    e = synth_events(20)
    cols = {k: np.asarray(e[k]) for k in "xypt"}
    with pytest.raises(ValueError, match=r"geometry=\(width, height\)"):
        ue.write(str(tmp_path / "x.npy"), cols)
    assert ue.write(str(tmp_path / "y.npy"), cols, geometry=(320, 320)) > 0
