"""Forked stream handles must reject use before touching inherited synchronization."""
import gc
import os
from pathlib import Path
import signal
import select

import pytest
import event_vision_sdk as ue


pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="requires Linux fork")


def child_result(action, timeout=60):
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            action()
            result = "returned"
        except BaseException as error:
            result = type(error).__name__ + ":" + str(error)
        os.write(write_fd, result.encode())
        os._exit(0)
    os.close(write_fd)
    # Pipe readiness synchronizes completion. The timeout only contains an
    # inherited-lock deadlock; there is no polling cadence or speed threshold.
    readable, _, _ = select.select([read_fd], [], [], timeout)
    if readable:
        result = os.read(read_fd, 65536).decode()
        os.waitpid(pid, 0)
        os.close(read_fd)
        return result
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    os.close(read_fd)
    return "timed out"


def test_today_inherited_stream_refuses_after_fork(raw_files):
    hdf5 = Path(__file__).resolve().parents[2] / "unievent-hdf5/fixtures/tiny_1.hdf5"
    for path, prefetch in ((raw_files["evt21"], 2), (raw_files["evt21"], 0), (hdf5, 0)):
        stream = ue.open(str(path), chunk_bytes=64).stream(prefetch=prefetch)
        next(stream)

        def drain():
            for _ in stream:
                pass

        operations = [drain, stream.close, lambda: stream.stats, stream.ledger,
                      stream.triggers, lambda: stream.done, lambda: stream.window,
                      lambda: stream.split, lambda: stream.layout, lambda: stream.geometry,
                      lambda: repr(stream), stream.__enter__]
        outcomes = [child_result(operation) for operation in operations]
        stream.close()
        assert outcomes == ["RuntimeError:open the stream after fork"] * len(operations), outcomes


def test_today_inherited_stream_drop_and_fresh_child_read(raw_files):
    stream = ue.open(str(raw_files["evt21"]), chunk_bytes=64).stream(prefetch=2)
    next(stream)
    holder = [stream]
    del stream

    def drop_then_read():
        holder.clear()
        gc.collect()
        events = ue.open(str(raw_files["evt21"])).read()
        if len(events) != 300000:
            raise AssertionError("fresh child read lost rows")

    outcome = child_result(drop_then_read)
    holder[0].close()
    assert outcome == "returned", outcome
