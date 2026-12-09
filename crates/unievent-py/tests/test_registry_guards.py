import numpy as np
import pytest
import event_vision_sdk as ue


def events(t):
    ev = np.zeros(len(t), dtype=ue.EVENT_DTYPE)
    ev['x'], ev['y'], ev['p'], ev['t'] = 1, 1, 1, t
    return ev


@pytest.mark.parametrize('t', [[10, 1 << 33], [-5], [1 << 32]])
def test_write_dat_refuses_a_time_its_32_bit_field_would_wrap(tmp_path, t):
    out = tmp_path / 'a.dat'
    try:
        ue.write_dat(str(out), events(t), geometry=(8, 8))
        refused = False
    except ValueError:
        refused = True
    assert refused and not out.exists(), 'WRITE_DAT_MUST_REFUSE_OR_KEEP_TIME'


def test_ue_write_dat_refuses_a_time_its_32_bit_field_would_wrap(tmp_path):
    out = tmp_path / 'a.dat'
    with pytest.raises(ValueError):
        ue.write(str(out), events([10, 1 << 33]), geometry=(8, 8))
    assert list(tmp_path.iterdir()) == []
