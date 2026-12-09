import os
import sys

import pytest

import event_vision_sdk as ue
from conftest import synth_events


def source(directory):
    path = str(directory / "a.raw")
    ue.write(path, synth_events(200), format="evt3")
    return path


def test_default_seal_sits_beside_the_source(tmp_path):
    path = source(tmp_path)
    assert ue.cert.seal(path) == path + ".ueseal"
    assert os.path.exists(path + ".ueseal")


def test_out_chooses_the_seal_path(tmp_path):
    path = source(tmp_path)
    out = str(tmp_path / "elsewhere.ueseal")
    assert ue.cert.seal(path, out=out) == out
    assert not os.path.exists(path + ".ueseal")
    assert ue.cert.certify(path, seal=out).file_identical


def test_docstring_names_out_and_the_default():
    assert "out" in ue.cert.seal.__doc__ and ".ueseal" in ue.cert.seal.__doc__


@pytest.mark.skipif(sys.platform == "win32" or hasattr(os, "geteuid") and os.geteuid() == 0, reason="needs a folder this user cannot write")
def test_read_only_folder_error_names_out(tmp_path):
    folder = tmp_path / "ro"
    folder.mkdir()
    path = source(folder)
    folder.chmod(0o555)
    try:
        with pytest.raises(PermissionError, match=r"out=") as e:
            ue.cert.seal(path)
        assert e.value.filename == path + ".ueseal"
        assert ue.cert.seal(path, out=str(tmp_path / "ok.ueseal")).endswith("ok.ueseal")
    finally:
        folder.chmod(0o755)
