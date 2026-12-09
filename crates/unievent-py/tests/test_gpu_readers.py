import os

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

from event_vision_sdk.gpu import _RPIECE, RvtStream, _Readers, _Up


@pytest.mark.parametrize("size", [0, 1, 4097, 3 * _RPIECE + 5])
def test_reader_pool_loads_the_same_bytes_as_the_single_reader(tmp_path, size):
    head = b"% evt 3.0\n% end\n"
    p = tmp_path / "x.raw"
    p.write_bytes(head + os.urandom(size))
    dev = torch.device("cuda")
    up = _Up(dev)
    a = RvtStream([], height=1, width=1)._load_raw(str(p), len(head), up)
    pool = _Readers(dev, 3)
    try:
        b = pool.load(str(p), len(head), up)
    finally:
        pool.close()
    torch.cuda.synchronize()
    assert a.numel() == b.numel() == size
    assert torch.equal(a.cpu(), b.cpu())


def test_reader_pool_reports_a_missing_file(tmp_path):
    pool = _Readers(torch.device("cuda"), 2)
    try:
        with pytest.raises(OSError):
            pool.load(str(tmp_path / "missing.raw"), 0, _Up(torch.device("cuda")))
    finally:
        pool.close()


def test_reader_pool_close_stops_every_thread():
    pool = _Readers(torch.device("cuda"), 4)
    th = list(pool.th)
    pool.close()
    assert th and not any(t.is_alive() for t in th)
