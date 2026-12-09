import json
import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux") or not hasattr(os, "fork"), reason="slabs are Linux only")


def run(code, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("EVENT_VISION_SDK_SLAB")}
    e.update(EVENT_VISION_SDK_DOUBLE_MAP="0", **env)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300, env=e)


PROBE = """
    import ctypes, os, numpy as np, event_vision_sdk as ue
    libc = ctypes.CDLL(None, use_errno=True)
    libc.read.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    libc.read.restype = ctypes.c_ssize_t
    page = os.sysconf("SC_PAGESIZE")
    keep = [np.asarray(c) for c in ue.open({path!r}).stream()]
    owned = sum(ue._native._slab_owns(a.__array_interface__["data"][0]) >= 0 for a in keep)
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        out = [0, 0]
        for a in keep:
            p = a.__array_interface__["data"][0]
            for q in range(p - p % page, p + a.nbytes, page):
                q = max(p, q)
                os.write(w, ctypes.string_at(q, 1))
                if libc.read(r, q, 1) == 1:
                    out[1] += 1
                else:
                    out[0] += ctypes.get_errno() == 14
                    os.read(r, 1)
        print("CHILD", *out, flush=True)
        os._exit(0)
    os.waitpid(pid, 0)
    print("PARENT", len(keep), owned)
"""


@pytest.mark.parametrize("hold", ["500", None])
def test_every_exported_slab_page_faults_on_a_write_after_a_fork(raw_files, hold):
    p = run(PROBE.format(path=str(raw_files["dat"])), EVENT_VISION_SDK_SLAB="2", **({} if hold is None else dict(EVENT_VISION_SDK_SLAB_HOLD_US=hold)))
    assert p.returncode == 0 and "CHILD" in p.stdout, "A_SLAB_STREAM_MUST_NOT_CRASH " + p.stderr[-800:]
    got = dict(line.split(" ", 1) for line in p.stdout.splitlines())
    chunks, owned = map(int, got["PARENT"].split())
    faulted, wrote = map(int, got["CHILD"].split())
    assert chunks > 2 and owned == chunks, "EVERY_CHUNK_MUST_COME_FROM_A_SLAB"
    assert faulted > 0 and wrote == 0, "SLAB_PAGES_MUST_FAULT_AFTER_FORK"


EQUAL = """
    import hashlib, numpy as np, event_vision_sdk as ue
    for cb in (8192, 65536, 262144):
        print(hashlib.sha256(b"".join(np.asarray(c).tobytes() for c in ue.open({path!r}, chunk_bytes=cb).stream())).hexdigest())
"""


@pytest.mark.parametrize("kind", ["evt3", "dat"])
def test_slab_streams_equal_plain_streams_byte_for_byte(raw_files, kind):
    code = EQUAL.format(path=str(raw_files[kind]))
    plain = run(code)
    assert plain.returncode == 0 and len(plain.stdout.split()) == 3, plain.stderr[-800:]
    for k, hold in (("2", "500"), ("8", "500"), ("1", "0")):
        assert run(code, EVENT_VISION_SDK_SLAB=k, EVENT_VISION_SDK_SLAB_HOLD_US=hold).stdout == plain.stdout, "SLAB_STREAMS_MUST_EQUAL_PLAIN_STREAMS"



MODE = """
    import json, numpy as np, event_vision_sdk as ue
    try:
        mode = list(ue._native._slab_mode())
    except ValueError as e:
        try:
            next(iter(ue.open({path!r}).stream()))
            stream = "opened"
        except Exception as s:
            stream = str(s)
        print(json.dumps(dict(error=str(e), stream=stream)))
        raise SystemExit
    owned = [sum(ue._native._slab_owns(np.asarray(c).__array_interface__["data"][0]) >= 0 for c in ue.open({path!r}, chunk_bytes=cb).stream()) for cb in (8192, 65536, 262144)]
    whole = ue._native._slab_owns(np.asarray(ue.read({path!r})).__array_interface__["data"][0]) >= 0
    print(json.dumps(dict(mode=mode, owned=owned, whole=bool(whole), high=ue._native._slab_stats()[1])))
"""


def mode(path, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("EVENT_VISION_SDK_")}
    e.update(env)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(MODE.format(path=str(path)))], capture_output=True, text=True, timeout=300, env=e)
    return json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else dict(crash=p.stderr[-800:])


@pytest.mark.parametrize("env", [{}, {"EVENT_VISION_SDK_DOUBLE_MAP": "0"}, {"EVENT_VISION_SDK_SLAB": "0", "EVENT_VISION_SDK_DOUBLE_MAP": "0"}])
def test_the_default_never_allocates_a_slab(raw_files, env):
    got = mode(raw_files["dat"], **env)
    assert got.get("mode", [None])[0] == 0 and got["owned"] == [0, 0, 0] and not got["whole"] and got["high"] == 0, "THE_DEFAULT_MUST_NEVER_ALLOCATE_A_SLAB " + json.dumps(got)


@pytest.mark.parametrize("env", [{"EVENT_VISION_SDK_SLAB": "65", "EVENT_VISION_SDK_DOUBLE_MAP": "0"}, {"EVENT_VISION_SDK_SLAB": "two", "EVENT_VISION_SDK_DOUBLE_MAP": "0"}, {"EVENT_VISION_SDK_SLAB": "2"},
                                 {"EVENT_VISION_SDK_SLAB": "2", "EVENT_VISION_SDK_DOUBLE_MAP": "1"}, {"EVENT_VISION_SDK_SLAB": "2", "EVENT_VISION_SDK_DOUBLE_MAP": "0", "EVENT_VISION_SDK_SLAB_HOLD_US": "soon"}])
def test_the_slab_mode_refuses_bad_settings(raw_files, env):
    got = mode(raw_files["dat"], **env)
    assert "EVENT_VISION_SDK_SLAB" in got.get("error", "") and "EVENT_VISION_SDK_SLAB" in got.get("stream", ""), "THE_SLAB_MODE_MUST_REFUSE_BAD_SETTINGS " + json.dumps(got)


def test_the_mode_delivers_at_once_and_leaves_whole_reads_alone(raw_files):
    got = mode(raw_files["dat"], EVENT_VISION_SDK_SLAB="2", EVENT_VISION_SDK_DOUBLE_MAP="0", EVENT_VISION_SDK_SEAL="1")
    k, hold, thp = got.get("mode", [None] * 3)
    assert (k, hold, thp) == (2, 0, True), "THE_SLAB_MODE_MUST_DELIVER_AT_ONCE " + json.dumps(got)
    assert all(n > 0 for n in got["owned"]) and not got["whole"], "THE_SLAB_MODE_MUST_SLAB_CHUNKS_AND_LEAVE_WHOLE_READS_ALONE " + json.dumps(got)
