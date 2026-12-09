import pathlib

import pytest

import event_vision_sdk as ue

TINY = pathlib.Path(__file__).resolve().parents[2] / "unievent-hdf5" / "fixtures" / "tiny_1.hdf5"


@pytest.mark.parametrize("keep", [48, 200, 1000])
def test_cut_prophesee_hdf5_reports_damage_not_a_missing_library(tmp_path, keep):
    cut = tmp_path / "cut.hdf5"
    cut.write_bytes(TINY.read_bytes()[:keep])
    with pytest.raises(ue.ReadError) as err:
        ue.open(str(cut)).read()
    assert "libhdf5" not in str(err.value), str(err.value)
