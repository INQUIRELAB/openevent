import gc
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as ue
import event_vision_sdk._arena as arena_module
from conftest import synth_arrays

CRATES = Path(__file__).resolve().parents[2]
FIXTURE = str(CRATES / "unievent-backend-genx320/fixtures/hand_wave2_slice.raw")


def test_read_into_refuses_an_out_not_aligned_for_its_records():
    n = len(ue.read(FIXTURE))
    raw = np.zeros(16 * n + 1, dtype=np.uint8)
    out = raw[1:].view(ue.EVENT_DTYPE)
    with pytest.raises(ValueError):
        ue.open(FIXTURE).read_into(out)


def test_a_misaligned_out_is_refused_before_the_decode_writes_it():
    code = (
        "import numpy as np, event_vision_sdk as ue\n"
        f"n = len(ue.read({FIXTURE!r}))\n"
        "out = np.zeros(16 * n + 1, dtype=np.uint8)[1:].view(ue.EVENT_DTYPE)\n"
        "try:\n"
        f"    ue.open({FIXTURE!r}).read_into(out)\n"
        "except ValueError:\n"
        "    print('refused')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "refused", f"READ_INTO_MUST_REFUSE_AN_OUT_NOT_ALIGNED_FOR_ITS_RECORDS: exit {r.returncode}, {r.stderr[-300:]}"


def test_an_arena_never_returns_fewer_rows_than_the_recording_holds(monkeypatch):
    class Growing:
        def __init__(self):
            self.reads = 0

        def read_into(self, out):
            self.reads += 1
            held = 100 if self.reads == 1 else 1000
            out[: min(len(out), held)] = np.zeros(1, dtype=ue.EVENT_DTYPE)
            return held

    monkeypatch.setattr(arena_module, "_open", lambda *a, **k: Growing())
    try:
        rows = ue.Arena().read("growing.raw")
    except (ValueError, RuntimeError):
        return
    assert len(rows) == 1000, "ARENA_MUST_RETURN_EVERY_EVENT_OR_RAISE"


def test_file_dataset_events_have_the_same_dtypes_with_and_without_the_arena():
    pytest.importorskip("torch", exc_type=ImportError)
    from event_vision_sdk.torch import FileDataset

    plain, arena = FileDataset([FIXTURE])[0]["data"], FileDataset([FIXTURE], arena=True)[0]["data"]
    assert {f: plain[f].dtype for f in "xypt"} == {f: arena[f].dtype for f in "xypt"}, "FILE_DATASET_DTYPES_MUST_NOT_DEPEND_ON_ARENA"


def _rss_bytes():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) * 1024
    pytest.skip("no /proc/self/status")


@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_a_fused_voxel_grid_keeps_no_copy_of_the_events_after_it_returns(tmp_path):
    n = 4_000_000
    x, y, p, t = synth_arrays(n=n, w=320, h=320, span=40_000_000)
    path = tmp_path / "big.raw"
    ue.write_raw(str(path), (x, y, p, t), format="evt2", geometry=(320, 320))
    del x, y, p, t
    gc.collect()
    while_alive = []

    def worker():
        ue.open(str(path)).represent("voxel", bins=5)
        gc.collect()
        while_alive.append(_rss_bytes())

    th = threading.Thread(target=worker)
    th.start()
    th.join()
    gc.collect()
    kept = while_alive[0] - _rss_bytes()
    assert kept < 13 * n // 4, f"FUSED_VOXEL_MUST_NOT_KEEP_THE_EVENTS_AFTER_IT_RETURNS: {kept} bytes freed only at thread exit"


@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_a_fused_voxel_grid_over_evt3_keeps_no_copy_of_the_events_after_it_returns(tmp_path):
    n = 4_000_000
    x, y, p, t = synth_arrays(n=n, w=320, h=320, span=40_000_000)
    path = tmp_path / "big3.raw"
    ue.write_raw(str(path), (x, y, p, t), format="evt3", geometry=(320, 320))
    del x, y, p, t
    gc.collect()
    while_alive = []

    def worker():
        ue.open(str(path)).represent("voxel", bins=5)
        gc.collect()
        while_alive.append(_rss_bytes())

    th = threading.Thread(target=worker)
    th.start()
    th.join()
    gc.collect()
    kept = while_alive[0] - _rss_bytes()
    assert kept < 13 * n // 4, f"FUSED_EVT3_VOXEL_MUST_NOT_KEEP_THE_EVENTS_AFTER_IT_RETURNS: {kept} bytes freed only at thread exit"


def test_read_into_leaves_the_rows_past_the_count_it_returns_as_they_were(tmp_path):
    data = bytearray(Path(FIXTURE).read_bytes())
    data[-241:] = bytes(241)
    path = tmp_path / "zero_tail.raw"
    path.write_bytes(bytes(data))
    sentinel = np.array((7, 7, 7, 7), dtype=ue.EVENT_DTYPE)
    rec = ue.open(str(path))
    n = rec.read_into(np.zeros(0, dtype=ue.EVENT_DTYPE))
    out = np.full(n + 64, sentinel)
    assert rec.read_into(out) == n
    assert np.array_equal(out[:n], np.asarray(ue.read(str(path))))
    assert (out[n:] == sentinel).all(), "READ_INTO_MUST_NOT_WRITE_PAST_THE_COUNT_IT_RETURNS"


def test_read_into_evt2_keeps_the_rows_past_the_count_it_returns(tmp_path):
    probe = tmp_path / "probe.raw"
    ue.write_raw(str(probe), ue.Events.from_arrays([1], [1], [1], [64], (640, 480)), format="evt2")
    data = probe.read_bytes()
    head = data[: data.index(b"% end\n") + 6]
    th, cd = 0x8000_0001, (1 << 28) | (5 << 22) | (3 << 11) | 4
    words = [th, cd] + [(6 << 22) | (2 << 11) | 2 if i % 9 == 8 else th for i in range(4096)]
    path = tmp_path / "time_high_suffix.raw"
    path.write_bytes(head + np.array(words, dtype="<u4").tobytes())
    sentinel = np.array((7, 7, 7, 7), dtype=ue.EVENT_DTYPE)
    rec = ue.open(str(path))
    n = rec.read_into(np.zeros(0, dtype=ue.EVENT_DTYPE))
    out = np.full(n + 4096, sentinel)
    assert rec.read_into(out) == n == 1 + 4096 // 9
    assert np.array_equal(out[:n], np.asarray(ue.read(str(path))))
    assert (out[n:] == sentinel).all(), "EVT2_READ_INTO_MUST_NOT_WRITE_PAST_THE_COUNT_IT_RETURNS"
