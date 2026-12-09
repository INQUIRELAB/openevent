import numpy as np
import pytest
import event_vision_sdk as ue


def test_review_ue_write_keeps_the_old_file_when_the_writer_refuses(tmp_path):
    out = tmp_path / 'saved.bin'
    original = b'previous recording\n' * 10
    out.write_bytes(original)
    ev = np.zeros(3, dtype=ue.EVENT_DTYPE)
    ev['x'], ev['y'], ev['p'], ev['t'] = [1, 2, 3], 1, 1, [9_000_000, 10, 20]
    with pytest.raises(ValueError, match='runs back'):
        ue.write(str(out), ev, format='atis', geometry=(8, 8))
    assert out.read_bytes() == original and sorted(p.name for p in tmp_path.iterdir()) == ['saved.bin'], 'UE_WRITE_MUST_KEEP_THE_OLD_TARGET'
