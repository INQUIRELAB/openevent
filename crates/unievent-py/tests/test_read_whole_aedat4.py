import numpy as np
import pytest

import event_vision_sdk as ue

NAMES = ["sample_data", "py_sample_data", "sparklers_LZ4", "sparklers_LZ4_HIGH", "sparklers_LZ4_unclosed", "sparklers_NONE", "sparklers_ZSTD", "80_balls_LZ4"]


@pytest.mark.parametrize("time_base", ["first", "absolute"])
@pytest.mark.parametrize("name", NAMES)
def test_whole_aedat4_read_matches_the_streamed_read(ref_dir, name, time_base):
    p = ref_dir / "data_extra/aedat4" / f"{name}.aedat4"
    if not p.exists():
        pytest.skip("Reference fixture absent")
    got = ue.read(str(p), time_base=time_base)
    want = ue.open(str(p), time_base=time_base).read(layout="aos")
    a, b = np.asarray(got), np.asarray(want)
    assert a.dtype == b.dtype and np.array_equal(a, b)
    assert got.ledger.to_dict() == want.ledger.to_dict()
    if len(b) > 2:
        t = b["t"]
        lo, hi = int(t[len(t) // 3]), int(t[2 * len(t) // 3])
        assert np.array_equal(np.asarray(got.window(lo, hi)), np.asarray(want.window(lo, hi)))
