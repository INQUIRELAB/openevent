import subprocess
import sys

import numpy as np
import pytest

import event_vision_sdk as ue


def dvs128(path, n, seed):
    rng = np.random.default_rng(seed)
    x, y, p = rng.integers(0, 128, n, dtype=np.uint32), rng.integers(0, 128, n, dtype=np.uint32), rng.integers(0, 2, n, dtype=np.uint32)
    t = (np.cumsum(rng.integers(0, 3, n)) + 1000).astype(np.int64)
    rec = np.empty(n, dtype=[("a", ">u4"), ("t", ">i4")])
    rec["a"], rec["t"] = (y << 8) | (x << 1) | p, t
    path.write_bytes(b"#!AER-DAT2.0\r\n# AEChip: DVS128\r\n" + rec.tobytes())
    return x, y, p, t


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the peak resident size from /proc")
def test_an_aedat2_stream_holds_one_chunk_not_the_file(tmp_path):
    path = tmp_path / "big.aedat"
    dvs128(path, 4_000_000, 1)
    code = f"""
import event_vision_sdk as ue
def status(key):
    return int(next(line for line in open("/proc/self/status") if line.startswith(key)).split()[1])
open("/proc/self/clear_refs", "w").write("5")
before = status("VmRSS")
n = sum(len(c) for c in ue.open({str(path)!r}).stream(n_events=65536))
print(n, status("VmHWM") - before)
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    n, grown_kib = map(int, run.stdout.split())
    assert n == 4_000_000 and grown_kib < 24 * 1024, f"AEDAT2_STREAM_MUST_HOLD_A_CHUNK_NOT_THE_FILE: {n} events, peak grew {grown_kib} KiB for a 32 MB file"


def test_an_aedat2_stream_and_read_return_the_written_records_and_one_ledger(tmp_path):
    path = tmp_path / "cut.aedat"
    x, y, p, t = dvs128(path, 300_000, 3)
    path.write_bytes(path.read_bytes() + b"\x00\x01\x02")
    for options, ex, ep in (({}, 127 - x, 1 - p), ({"convention": "raw"}, x, p)):
        stream = ue.open(str(path), **options).stream(n_events=50_000)
        streamed = np.concatenate([np.array(c, copy=True) for c in stream])
        whole = ue.read(str(path), **options)
        for got in (streamed, whole.records):
            assert all(np.array_equal(got[k], v) for k, v in (("x", ex), ("y", y), ("p", ep), ("t", t))), "AEDAT2_STREAM_AND_READ_MUST_RETURN_THE_RECORDS"
        assert stream.ledger().to_json() == whole.ledger.to_json() and "TruncatedStream" in whole.ledger.to_json(), "AEDAT2_STREAM_AND_READ_MUST_KEEP_ONE_LEDGER"
